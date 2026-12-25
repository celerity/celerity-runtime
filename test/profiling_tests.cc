#include "backend/profiled_kernel_event.h"
#include "instruction_batch.h"
#include "submission_profile.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <libenvpp/env.hpp>

#if CELERITY_SYCL_IS_SIMSYCL
#include <simsycl/system.hh>
#endif


namespace celerity::detail {

namespace cx = experimental;
using namespace std::chrono_literals;

static cx::host_timestamp host_time(const std::chrono::nanoseconds t) { return cx::host_timestamp(t); }
static cx::device_timestamp device_time(const std::chrono::nanoseconds t) { return cx::device_timestamp(t); }

static cx::local_event submit_host_task(queue& q) {
	return q.submit([](handler& cgh) { cgh.host_task(on_master_node, [] {}); });
}

TEST_CASE_METHOD(test_utils::runtime_fixture, "submissions are not profiled unless requested before the runtime starts", "[profiling]") {
	const auto diagnostic = GENERATE("on", "off");
	const env::scoped_test_environment env("CELERITY_PROFILE_KERNEL", diagnostic);
	const bool explicit_init = GENERATE(false, true);
	if(explicit_init) { runtime::init(nullptr, nullptr); }
	queue q;
	const auto event = submit_host_task(q);
	CHECK_FALSE(event.valid());
	CHECK_THROWS_AS(event.try_get_profiling_info(), std::logic_error);
	CHECK_THROWS_AS(cx::aggregate_event(event), std::logic_error);
	CHECK_THROWS_AS(cx::recalibrate_profiling_clocks(q), std::logic_error);
	CHECK_THROWS_AS(cx::enable_profiling(), std::logic_error);
	CHECK_FALSE(submit_host_task(q).valid());
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "profiling applies to every queue of the runtime", "[profiling]") {
	const auto clock = GENERATE(cx::profiling_clock::shared, cx::profiling_clock::local);
	cx::enable_profiling(clock);
	SECTION("when a queue starts the runtime") {}
	SECTION("when a buffer starts the runtime") { buffer<int, 1> buf(1); }
	SECTION("when the runtime is started explicitly") { runtime::init(nullptr, nullptr); }

	{
		queue initial;
		CHECK(submit_host_task(initial).valid());
	}
	queue q;
	queue other;
	auto copy = q;
	const auto event = submit_host_task(copy);
	CHECK(event.valid());
	CHECK(submit_host_task(other).valid());
	q.wait();
	REQUIRE(event.try_get_profiling_info());
	CHECK(event.try_get_profiling_info()->calibration.has_value() == (clock == cx::profiling_clock::shared));

	// Repeating the request is harmless, but the clock cannot change anymore.
	CHECK_NOTHROW(cx::enable_profiling(clock));
	CHECK_THROWS_AS(cx::enable_profiling(clock == cx::profiling_clock::shared ? cx::profiling_clock::local : cx::profiling_clock::shared), std::logic_error);
	if(clock == cx::profiling_clock::local) { CHECK_THROWS_AS(cx::recalibrate_profiling_clocks(q), std::logic_error); }
}

static cx::local_event submit_write(queue& q, buffer<int, 1>& buf, const size_t oversubscription = 1) {
	return q.submit([&](handler& cgh) {
		accessor w{buf, cgh, access::one_to_one{}, write_only, no_init};
		if(oversubscription > 1) { cx::hint(cgh, cx::hints::oversubscribe{oversubscription}); }
		cgh.parallel_for(buf.get_range(), [=](item<1> i) { w[i] = 42; });
	});
}

static bool has_profiled_launch(const cx::event_profile& profile) {
	return std::any_of(profile.kernels.begin(), profile.kernels.end(),
	    [](const auto& k) { return runtime_testspy::device_supports_profiling(runtime::get_instance(), k.device_id); });
}

static void check_device_launches(const cx::event_profile& profile) {
	const auto& rt = runtime::get_instance();
	CHECK(profile.instruction_build_end <= profile.kernel_submit_begin);
	CHECK(profile.kernel_submit_end <= profile.complete);
	const bool any_timed = has_profiled_launch(profile);
	REQUIRE(profile.command_submit.has_value() == any_timed);
	REQUIRE(profile.command_start.has_value() == any_timed);
	REQUIRE(profile.command_end.has_value() == any_timed);
	for(size_t i = 0; i < profile.kernels.size(); ++i) {
		const auto& k = profile.kernels[i];
		REQUIRE(k.device_id < runtime_testspy::get_num_local_devices(rt));
		CHECK(k.launch_index == i);
		CHECK(profile.kernel_submit_begin <= k.kernel_submit_begin);
		CHECK(k.kernel_submit_begin <= k.kernel_submit_end);
		CHECK(k.kernel_submit_end <= profile.kernel_submit_end);
		CHECK(k.kernel_submit_end <= k.complete);
		CHECK(k.complete <= profile.complete);
		const bool timed = runtime_testspy::device_supports_profiling(rt, k.device_id);
		REQUIRE(k.command_submit.has_value() == timed);
		REQUIRE(k.command_start.has_value() == timed);
		REQUIRE(k.command_end.has_value() == timed);
		if(!timed) {
			CHECK(k.raw_command_submit == 0);
			CHECK(k.raw_command_start == 0);
			CHECK(k.raw_command_end == 0);
			continue;
		}
		CHECK(*k.command_submit - *profile.command_submit >= 0ns);
		CHECK(*k.command_start - *profile.command_start >= 0ns);
		CHECK(*profile.command_end - *k.command_end >= 0ns);
		CHECK(*k.command_end - *k.command_start == std::chrono::nanoseconds(k.raw_command_end - k.raw_command_start));
		if(!profile.calibration) {
			CHECK(k.command_submit->time_since_epoch() == std::chrono::nanoseconds(k.raw_command_submit));
			CHECK(k.command_start->time_since_epoch() == std::chrono::nanoseconds(k.raw_command_start));
			CHECK(k.command_end->time_since_epoch() == std::chrono::nanoseconds(k.raw_command_end));
			CHECK(k.device_clock_correction == 0ns);
		} else {
			CHECK(profile.to_host_time(*k.command_submit) >= k.kernel_submit_begin);
			CHECK(profile.to_host_time(*k.command_submit) <= k.kernel_submit_end);
			CHECK(k.command_start >= k.command_submit);
			if(*k.command_end - *k.command_start <= k.complete - profile.to_host_time(*k.command_submit)) {
				CHECK(profile.to_host_time(*k.command_end) <= k.complete);
			} else {
				CHECK(k.command_start == k.command_submit);
			}
		}
	}
}

static void check_build_timestamps(const cx::event_profile& p) {
	REQUIRE(p.submit);
	CHECK(p.submit <= p.task_build_begin);
	CHECK(p.task_build_begin <= p.task_build_end);
	CHECK(p.task_build_end <= p.command_build_begin);
	CHECK(p.command_build_begin <= p.command_build_end);
	CHECK(p.command_build_end <= p.instruction_build_begin);
	CHECK(p.instruction_build_begin <= p.instruction_build_end);
	CHECK(p.instruction_build_end <= p.complete);
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "a dry run profiles scheduling without execution", "[profiling]") {
	test_utils::allow_max_log_level(log_level::warn);
	const env::scoped_test_environment env("CELERITY_DRY_RUN_NODES", "3");
	const auto clock = GENERATE(cx::profiling_clock::shared, cx::profiling_clock::local);
	cx::enable_profiling(clock);
	queue q;
	cx::set_lookahead(q, cx::lookahead::infinite);
	buffer<int, 1> buf(64);
	const auto write = submit_write(q, buf);
	const auto read = q.submit([&](handler& cgh) {
		accessor r{buf, cgh, access::all{}, read_only_host_task};
		cgh.host_task(on_master_node, [=] { (void)r; });
	});

	const auto info = write.get_profiling_info();
	check_build_timestamps(info);
	CHECK(info.node_id == 0);
	CHECK(info.calibration.has_value() == (clock == cx::profiling_clock::shared));
	CHECK(info.kernels.empty());
	CHECK_FALSE(info.kernel_submit_begin);
	CHECK_FALSE(info.command_start);
	CHECK_FALSE(info.transfer_begin);

	// Only this process exists, however many nodes it simulates.
	const auto all = cx::aggregate_events({read, write});
	REQUIRE(all.size() == 2);
	REQUIRE(all[0].profiles().size() == 1);
	check_build_timestamps(all[0].profiles()[0]);
	CHECK(all[0].host_task_start.num_readings() == 0);
	CHECK((all[0].submit - all[1].submit).min() >= 0ns);
	CHECK(all[1].complete.values()[0] == info.complete);
	if(clock == cx::profiling_clock::shared) { CHECK_NOTHROW(cx::recalibrate_profiling_clocks(q)); }
}

#if CELERITY_SYCL_IS_SIMSYCL

TEST_CASE_METHOD(test_utils::profiling_fixture, "devices without queue profiling report host timestamps only", "[profiling]") {
	const struct restore_system {
		restore_system() = default;
		restore_system(const restore_system&) = delete;
		restore_system(restore_system&&) = delete;
		restore_system& operator=(const restore_system&) = delete;
		restore_system& operator=(restore_system&&) = delete;
		~restore_system() { simsycl::configure_system(simsycl::get_default_system_config()); }
	} restore;

	// Disable the aspect on a single device or on all of them.
	const bool on_all_devices = GENERATE(false, true);
	const auto clock = GENERATE(cx::profiling_clock::shared, cx::profiling_clock::local);
	auto system = simsycl::get_default_system_config();
	bool first_device = true;
	for(auto& [id, device] : system.devices) {
		std::erase(device.aspects, sycl::aspect::queue_profiling);
		device.queue_profiling = !on_all_devices && !first_device;
		if(device.queue_profiling) { device.aspects.push_back(sycl::aspect::queue_profiling); }
		first_device = false;
	}
	simsycl::configure_system(system);

	const auto native_timing = GENERATE("on", "off");
	const env::scoped_test_environment env("CELERITY_PROFILE_KERNEL", native_timing);
	cx::enable_profiling(clock);
	queue q;
	const auto num_devices = runtime_testspy::get_num_local_devices(runtime::get_instance());

	buffer<int, 1> buf(1024);
	const auto first = submit_write(q, buf).get_profiling_info();
	const auto second = submit_write(q, buf).get_profiling_info();
	check_build_timestamps(first);
	REQUIRE(first.kernels.size() == num_devices);
	REQUIRE(second.kernels.size() == num_devices);
	check_device_launches(first);
	check_device_launches(second);
	if(on_all_devices) {
		CHECK_FALSE(first.command_start);
		CHECK(test_utils::log_contains_substring(log_level::warn, "does not support sycl::aspect::queue_profiling"));
	}

	const auto all = cx::aggregate_event(q.submit([&](handler& cgh) {
		accessor w{buf, cgh, access::one_to_one{}, read_write};
		cgh.parallel_for(buf.get_range(), [=](item<1> i) { w[i] += 1; });
	}));
	CHECK(all.kernel_submit_end.num_readings() == 1);
	CHECK(all.command_end.num_readings() == (has_profiled_launch(all.profiles().front()) ? 1 : 0));
	CHECK((all.command_end - all.command_start).num_readings() == all.command_end.num_readings());
	if(clock == cx::profiling_clock::shared) { CHECK_NOTHROW(cx::recalibrate_profiling_clocks(q)); }
}

#endif // CELERITY_SYCL_IS_SIMSYCL

TEST_CASE_METHOD(test_utils::profiling_fixture, "a local event outlives the queue and reports all device launches", "[profiling]") {
	const auto threads = GENERATE("on", "off");
	const auto mode = GENERATE(cx::profiling_clock::shared, cx::profiling_clock::local);
	const env::scoped_test_environment env(
	    std::unordered_map<std::string, std::string>{{"CELERITY_PROFILE_KERNEL", "off"}, {"CELERITY_BACKEND_DEVICE_SUBMISSION_THREADS", threads}});

	cx::enable_profiling(mode);
	cx::local_event event;
	{
		queue q;
		cx::set_lookahead(q, cx::lookahead::infinite);
		buffer<int, 1> buf(1024);
		event = submit_write(q, buf, 2);
		CHECK(event.valid());
		CHECK_FALSE(event.try_get_profiling_info());
		q.wait();
		const auto read = q.submit([&](handler& cgh) {
			accessor r{buf, cgh, access::all{}, read_only_host_task};
			cgh.host_task(on_master_node, [=] { (void)r; });
		});
		q.wait();
		const auto info = read.try_get_profiling_info();
		REQUIRE(info);
		check_build_timestamps(*info);
		CHECK(info->kernels.empty());
		CHECK_FALSE(info->kernel_submit_begin);
		CHECK_FALSE(info->command_submit);
		CHECK_FALSE(info->command_start);
		CHECK_FALSE(info->command_end);
		CHECK_FALSE(info->network_begin);
		CHECK_FALSE(info->network_end);
		REQUIRE(info->copy_begin);
		CHECK(info->transfer_begin == info->copy_begin);
		CHECK(info->transfer_end == info->copy_end);
		CHECK(info->copy_begin <= info->copy_end);
		CHECK(info->copy_end <= info->host_task_start);
		CHECK(info->host_task_start <= info->host_task_end);
		CHECK(info->host_task_end <= info->complete);
	}

	const auto copy = event;
	const auto info = event.try_get_profiling_info();
	REQUIRE(info);
	check_build_timestamps(*info);
	CHECK(info->node_id == 0);
	CHECK(info->task_id > 0);
	CHECK_FALSE(info->host_task_start);
	CHECK_FALSE(info->host_task_end);
	CHECK_FALSE(info->transfer_begin);
	CHECK_FALSE(info->transfer_end);
	CHECK(info->calibration.has_value() == (mode == cx::profiling_clock::shared));
	if(info->calibration) {
		CHECK(info->calibration->age >= 0ns);
		CHECK(info->calibration->host_uncertainty == 0ns);
		CHECK(info->calibration->device_uncertainty >= 0ns);
	}
	const auto num_devices = runtime_testspy::get_num_local_devices(runtime::get_instance());
	REQUIRE(info->kernels.size() == num_devices * 2);
	check_device_launches(*info);
	const auto again = copy.try_get_profiling_info();
	REQUIRE(again);
	CHECK(again->complete == info->complete);
	CHECK(again->command_start == info->command_start);
	CHECK(again->command_end == info->command_end);
}

namespace {
	struct transiently_failing_sycl_event {
		std::reference_wrapper<int> start_queries;

		template <typename Info>
		auto get_info() const {
			return sycl::info::event_command_status::complete;
		}

		template <typename Info>
		uint64_t get_profiling_info() const {
			if constexpr(std::is_same_v<Info, sycl::info::event_profiling::command_start>) {
				if(++start_queries.get() == 1) throw std::runtime_error("Native query failed");
			}
			return 0;
		}
	};
} // namespace

TEST_CASE("a failed diagnostic timing query leaves the profile error visible to the reader", "[profiling]") {
	int start_queries = 0;
	auto event = make_async_event<sycl_backend_detail::profiled_kernel_event<transiently_failing_sycl_event>>(
	    transiently_failing_sycl_event{start_queries}, host_time_interval{}, true);
	CHECK_FALSE(event.get_native_execution_time());
	CHECK(start_queries == 1);
	CHECK_THROWS_WITH(event.get_kernel_timestamps(), "Native query failed");
	CHECK_THROWS_WITH(event.get_kernel_timestamps(), "Native query failed");
	CHECK(start_queries == 1);
}

TEST_CASE("native timestamps are queried once and only on demand", "[profiling]") {
	struct counted_event : async_event_impl {
		explicit counted_event(int& queries, const bool fail = false) : queries(queries), fail(fail) {}
		bool is_complete() override { return true; }
		std::optional<kernel_timestamps> get_kernel_timestamps() override {
			++queries;
			if(fail) throw std::runtime_error("Native query failed");
			return kernel_timestamps{{}, kernel_timestamps::device_times{static_cast<uint64_t>(-2), static_cast<uint64_t>(-1), 1}};
		}
		int& queries;
		bool fail;
	};

	int queries = 0;
	{
		profiling_clock_mapping mapping;
		submission_profile profile(mapping, 0, {});
		const bool fail = GENERATE(false, true);
		profile.kernels.push_back({0, make_async_event<counted_event>(queries, fail)});
		profile.all_batches_received = true;
		profile.complete_if_ready();
		CHECK(profile.is_ready());
		CHECK(queries == 0);
		SECTION("reading twice") {
			if(fail) {
				CHECK_THROWS_AS(profile.get(), std::runtime_error);
				CHECK_THROWS_AS(profile.get(), std::runtime_error);
			} else {
				CHECK(profile.get().command_submit == cx::device_timestamp(-2ns));
				CHECK(profile.get().command_start == cx::device_timestamp(-1ns));
				CHECK(profile.get().command_end == cx::device_timestamp(1ns));
			}
			CHECK(queries == 1);
			CHECK(profile.kernels.empty());
			return;
		}
		SECTION("discarding") {}
	}
	CHECK(queries == 0);
}

namespace {
	struct timed_event : async_event_impl {
		explicit timed_event(const kernel_timestamps& times) : times(times) {}
		bool is_complete() override { return true; }
		std::optional<kernel_timestamps> get_kernel_timestamps() override { return times; }
		kernel_timestamps times;
	};
} // namespace

TEST_CASE("local device windows span the signed boundary and counter zero", "[profiling]") {
	const auto boundary = GENERATE(uint64_t{1} << 63, uint64_t{0});
	submission_profile profile(profiling_clock_mapping{}, 0, {});
	for(const uint64_t start : {boundary - 5, boundary + 5}) {
		const kernel_timestamps times{{}, kernel_timestamps::device_times{start - 1, start, start + 2}};
		profile.kernels.push_back({0, make_async_event<timed_event>(times)});
	}
	if(GENERATE(false, true)) { std::reverse(profile.kernels.begin(), profile.kernels.end()); }
	profile.all_batches_received = true;
	profile.complete_if_ready();

	const auto& info = profile.get();
	CHECK(info.command_submit == profile.mapping.from_device(boundary - 6));
	CHECK(info.command_start == profile.mapping.from_device(boundary - 5));
	CHECK(info.command_end == profile.mapping.from_device(boundary + 7));
	CHECK(*info.command_end - *info.command_start == 12ns);
	CHECK(*info.command_start - *info.command_end == -12ns);
	const auto all = cx::aggregated_event({info});
	CHECK((all.command_end - all.command_start).min() == 12ns);
}

TEST_CASE("shared device timestamps are reconciled with the host's observations", "[profiling]") {
	using time_point = submission_profile::clock::time_point;

	// The host submits between 100 and 110 and observes completion at 200. The device clock reads 1000 at host time zero.
	const bool shared = GENERATE(true, false);
	profiling_clock_mapping mapping;
	if(shared) { mapping.calibration.emplace().device_origin = 1000; }
	submission_profile profile(mapping, 0, {});
	const auto add_launch = [&](const uint64_t submit, const uint64_t start, const uint64_t end) {
		const kernel_timestamps times{{time_point(100ns), time_point(110ns)}, kernel_timestamps::device_times{submit, start, end}};
		auto& launch = profile.kernels.emplace_back();
		launch.event = make_async_event<timed_event>(times);
		launch.completed = time_point(200ns);
	};
	add_launch(1105, 1120, 1180); // consistent
	add_launch(1055, 1070, 1130); // device clock 50 behind
	add_launch(1165, 1180, 1240); // device clock 60 ahead
	add_launch(1165, 1150, 1290); // ahead, and too long to end before the observed completion
	add_launch(1107, 1002, 1022); // earliest raw start, but the second launch starts earlier after reconciliation
	profile.all_batches_received = true;
	profile.complete_if_ready();

	const auto& info = profile.get();
	REQUIRE(info.kernels.size() == 5);
	struct expectation {
		std::chrono::nanoseconds submit, start, end, correction;
	};
	const std::vector<expectation> raw{{1105ns, 1120ns, 1180ns, 0ns}, {1055ns, 1070ns, 1130ns, 0ns}, {1165ns, 1180ns, 1240ns, 0ns},
	    {1165ns, 1150ns, 1290ns, 0ns}, {1107ns, 1002ns, 1022ns, 0ns}};
	const std::vector<expectation> reconciled{
	    {105ns, 120ns, 180ns, 0ns}, {100ns, 100ns, 160ns, 30ns}, {110ns, 140ns, 200ns, -40ns}, {110ns, 110ns, 250ns, -40ns}, {107ns, 107ns, 127ns, 105ns}};
	const auto& expected = shared ? reconciled : raw;
	for(size_t i = 0; i < info.kernels.size(); ++i) {
		CAPTURE(i);
		const auto& k = info.kernels[i];
		CHECK(k.kernel_submit_begin == host_time(100ns));
		CHECK(k.kernel_submit_end == host_time(110ns));
		CHECK(k.complete == host_time(200ns));
		CHECK(k.command_submit == device_time(expected[i].submit));
		CHECK(k.command_start == device_time(expected[i].start));
		CHECK(k.command_end == device_time(expected[i].end));
		CHECK(k.device_clock_correction == expected[i].correction);
		CHECK(*k.command_end - *k.command_start == std::chrono::nanoseconds(k.raw_command_end - k.raw_command_start));
	}
	CHECK(info.kernels[1].raw_command_start == 1070);
	CHECK(info.command_submit == device_time(shared ? 100ns : 1055ns));
	CHECK(info.command_start == device_time(shared ? 100ns : 1002ns));
	CHECK(info.command_end == device_time(shared ? 250ns : 1290ns));

	const auto all = cx::aggregated_event({info});
	CHECK((all.command_start - all.command_submit).min() == *info.command_start - *info.command_submit);
	CHECK((all.command_end - all.command_start).max() == *info.command_end - *info.command_start);
}

TEST_CASE("the executor tolerates events without timing information", "[profiling]") {
	// A backend that was not asked for timing returns plain events. Retiring them must not fail on the executor thread.
	instruction_profiler profiler;
	const auto profile = std::make_shared<submission_profile>(profiling_clock_mapping{}, 0, submission_profile::clock::now());
	const auto kernel = std::make_unique<device_kernel_instruction>(instruction_id(1), 0, device_id(0), device_kernel_launcher{}, box<3>(),
	    buffer_access_allocation_map{}, buffer_access_allocation_map{},
	    0 //
	    CELERITY_DETAIL_IF_ACCESSOR_BOUNDARY_CHECK(, task_type::device_compute, task_id(1), "task"));
	const auto host_task =
	    std::make_unique<host_task_instruction>(instruction_id(2), 0, host_task_launcher{}, box<3>(), range<3>(), buffer_access_allocation_map{},
	        collective_group_id() //
	        CELERITY_DETAIL_IF_ACCESSOR_BOUNDARY_CHECK(, task_type::host_compute, task_id(1), "task"));
	const auto unlaunched = std::make_unique<device_kernel_instruction>(instruction_id(3), 0, device_id(0), device_kernel_launcher{}, box<3>(),
	    buffer_access_allocation_map{}, buffer_access_allocation_map{},
	    0 //
	    CELERITY_DETAIL_IF_ACCESSOR_BOUNDARY_CHECK(, task_type::device_compute, task_id(1), "task"));
	profiler.track({{kernel.get(), host_task.get(), unlaunched.get()}, {}}, {profile, true});

	auto untimed = make_complete_event();
	CHECK_NOTHROW(profiler.retire(instruction_id(1), &untimed));
	untimed = make_complete_event();
	CHECK_NOTHROW(profiler.retire(instruction_id(2), &untimed));
	CHECK_NOTHROW(profiler.retire(instruction_id(3)));
	CHECK(profiler.empty());
	REQUIRE(profile->is_ready());

	// The host task ran without a recorded interval. A launch without timestamps is an error that only the reader sees.
	CHECK_THROWS_AS(profile->get(), std::runtime_error);
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "discarding a pending event releases its profile without cancelling the task", "[profiling]") {
	bool ran = false;
	cx::enable_profiling(cx::profiling_clock::local);
	queue q;
	auto& rt = runtime::get_instance();
	std::promise<void> release;
	const auto gate = release.get_future().share();
	scheduler_testspy::begin_inspect_thread(runtime_testspy::get_schdlr(rt), {[gate](const auto&) { gate.wait_for(5s); }});

	auto profile = rt.begin_profiling();
	const auto observer = std::weak_ptr(profile);
	rt.submit(invoke_command_group_function([&](handler& cgh) { cgh.host_task(on_master_node, [&] { ran = true; }); }), profile);
	profile.reset();
	const auto discarded = observer.expired();
	release.set_value();
	q.wait();
	CHECK(discarded);
	CHECK(ran);
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "event copies can be queried concurrently after graph pruning", "[profiling]") {
	cx::enable_profiling();
	queue q;
	buffer<int, 1> buf(64);
	const auto event = submit_write(q, buf);
	q.wait();
	submit_write(q, buf); // prunes the previous epoch
	std::promise<void> start;
	const auto gate = start.get_future().share();
	const auto read = [event, gate] {
		gate.wait();
		return event.try_get_profiling_info().value();
	};
	auto a = std::async(std::launch::async, read);
	auto b = std::async(std::launch::async, read);
	start.set_value();
	const auto first = a.get();
	const auto second = b.get();
	REQUIRE_FALSE(first.kernels.empty());
	CHECK(first.command_submit == second.command_submit);
	CHECK(first.command_start == second.command_start);
	CHECK(first.command_end == second.command_end);
	CHECK(first.complete == second.complete);
}

TEST_CASE("completion requires the final instruction batch even on an idle node", "[profiling]") {
	instruction_profiler profiler;
	const auto profile = std::make_shared<submission_profile>(profiling_clock_mapping{}, 0, submission_profile::clock::now());
	profiler.track({}, {profile, false});
	CHECK_FALSE(profile->is_ready());
	profiler.track({}, {profile, true});
	CHECK(profile->is_ready());
	CHECK(profile->get().complete >= profile->get().submit);
	CHECK(profiler.empty());
}

template <typename A, typename B>
concept subtractable = requires(A a, B b) { a - b; };
template <typename A, typename B>
concept comparable = requires(A a, B b) { a < b; };
template <typename T>
concept convertible_to_host_time = requires(T t) { t.to_host_time(); };

// Host and device clocks are unrelated unless calibrated, so mixing their timestamps must not compile.
static_assert(subtractable<cx::host_timestamp, cx::host_timestamp>);
static_assert(subtractable<cx::device_timestamp, cx::device_timestamp>);
static_assert(!subtractable<cx::device_timestamp, cx::host_timestamp>);
static_assert(!subtractable<cx::host_timestamp, cx::device_timestamp>);
static_assert(!comparable<cx::device_timestamp, cx::host_timestamp>);
static_assert(!std::is_convertible_v<cx::device_timestamp, cx::host_timestamp>);
static_assert(subtractable<cx::aggregate_timestamp<cx::device_timestamp>, cx::aggregate_timestamp<cx::device_timestamp>>);
static_assert(!subtractable<cx::aggregate_timestamp<cx::device_timestamp>, cx::aggregate_timestamp<cx::host_timestamp>>);
static_assert(!subtractable<cx::aggregate_timestamp<cx::host_timestamp>, cx::aggregate_timestamp<cx::device_timestamp>>);
static_assert(convertible_to_host_time<cx::aggregate_timestamp<cx::device_timestamp>>);
static_assert(!convertible_to_host_time<cx::aggregate_timestamp<cx::host_timestamp>>);
static_assert(std::is_same_v<decltype(cx::aggregated_event::submit), cx::aggregate_timestamp<cx::host_timestamp>>);
static_assert(std::is_same_v<decltype(cx::aggregated_event::command_start), cx::aggregate_timestamp<cx::device_timestamp>>);

TEST_CASE("profiling ranges own their elements when accessed on temporaries", "[profiling]") {
	using timestamp = cx::aggregate_timestamp<cx::host_timestamp>;
	static_assert(std::is_lvalue_reference_v<decltype(std::declval<const timestamp&>().values())>);
	static_assert(std::is_lvalue_reference_v<decltype(std::declval<const cx::aggregate_duration&>().values())>);
	static_assert(std::is_lvalue_reference_v<decltype(std::declval<const cx::aggregated_event&>().profiles())>);
	static_assert(!std::is_reference_v<decltype(std::declval<const timestamp&&>().values())>);
	static_assert(!std::is_reference_v<decltype(std::declval<const cx::aggregate_duration&&>().values())>);
	static_assert(!std::is_reference_v<decltype(std::declval<const cx::aggregated_event&&>().profiles())>);

	cx::event_profile profile;
	profile.submit = host_time(1ns);
	profile.complete = host_time(4ns);
	const auto event = cx::aggregated_event({profile});
	for(const auto& duration : (event.complete - event.submit).values()) {
		CHECK(duration == 3ns);
	}
	for(const auto& value : cx::aggregated_event({profile}).submit.values()) {
		CHECK(value == profile.submit);
	}
	for(const auto& p : cx::aggregated_event({profile}).profiles()) {
		CHECK(p.complete == profile.complete);
	}
}

TEST_CASE("aggregate timestamps retain their profiles and can be read concurrently", "[profiling]") {
	cx::aggregate_timestamp<cx::device_timestamp> start;
	CHECK(start.values().empty());
	CHECK(start.num_readings() == 0);
	CHECK((start - start).values().empty());
	{
		std::vector<cx::event_profile> profiles(2);
		profiles[0].calibration.emplace();
		profiles[1].calibration.emplace();
		profiles[1].node_id = 1;
		profiles[1].command_start = device_time(5ns);
		profiles[1].submit = host_time(1ns);
		const cx::aggregated_event event(std::move(profiles));
		start = event.command_start;
		CHECK((start.to_host_time() - event.submit).min() == 4ns);
	}

	const auto converted = start.to_host_time();
	std::promise<void> release;
	const auto gate = release.get_future().share();
	const auto read = [converted, gate] {
		gate.wait();
		return &converted.values();
	};
	auto a = std::async(std::launch::async, read);
	auto b = std::async(std::launch::async, read);
	release.set_value();
	CHECK(a.get() == &converted.values());
	CHECK(b.get() == &converted.values());
	CHECK(converted.values() == std::vector<std::optional<cx::host_timestamp>>{std::nullopt, host_time(5ns)});
	CHECK(start.values() == std::vector<std::optional<cx::device_timestamp>>{std::nullopt, device_time(5ns)});
	CHECK(start.last() == device_time(5ns));
}

TEST_CASE("aggregate timestamps preserve node positions and skip absent stages", "[profiling]") {
	std::vector<cx::event_profile> profiles(4);
	for(size_t i = 0; i < profiles.size(); ++i) {
		profiles[i].node_id = i;
		profiles[i].calibration.emplace();
		profiles[i].submit = host_time(10ns);
	}
	profiles[0].command_start = device_time(13ns);
	profiles[2].command_start = device_time(-4ns);
	profiles[3].command_start = device_time(0ns);
	profiles[0].command_end = device_time(17ns);
	profiles[1].command_end = device_time(22ns);
	profiles[2].command_end = device_time(2ns);
	profiles[3].command_end = device_time(6ns);

	const auto event = cx::aggregated_event(profiles);
	CHECK(
	    event.command_start.values() == std::vector<std::optional<cx::device_timestamp>>{device_time(13ns), std::nullopt, device_time(-4ns), device_time(0ns)});
	CHECK(event.command_start.num_readings() == 3);
	CHECK(event.command_start.first() == device_time(-4ns));
	CHECK(event.command_start.last() == device_time(13ns));
	CHECK(event.command_end.num_readings() == 4);
	CHECK(event.copy_end.num_readings() == 0);
	CHECK_FALSE(event.copy_end.first());
	CHECK_FALSE(event.copy_end.last());

	const auto duration = event.command_end - event.command_start;
	CHECK(duration.num_readings() == 3);
	CHECK(duration.min() == 4ns);
	CHECK(duration.max() == 6ns);
	CHECK(duration.mean()->count() == Catch::Approx(16.0 / 3));
	CHECK(duration.median() == 6ns);
	CHECK_FALSE(duration.values()[1]);

	const auto none = event.copy_end - event.copy_begin;
	CHECK(none.num_readings() == 0);
	CHECK_FALSE(none.min());
	CHECK_FALSE(none.max());
	CHECK_FALSE(none.mean());
	CHECK_FALSE(none.median());

	// Comparing a device with a host timestamp takes an explicit conversion, which exists for shared clocks only.
	CHECK(profiles[0].to_host_time(device_time(13ns)) == host_time(13ns));
	const auto since_submit = event.command_end.to_host_time() - event.submit;
	CHECK(since_submit.values() == std::vector<std::optional<std::chrono::nanoseconds>>{7ns, 12ns, -8ns, -4ns});
	CHECK(since_submit.min() == -8ns);
	CHECK(since_submit.max() == 12ns);
	CHECK(since_submit.mean()->count() == 1.75);
	CHECK(since_submit.median()->count() == 1.5);
	CHECK(event.command_start.to_host_time().first() == host_time(-4ns));

	profiles.pop_back();
	CHECK_THROWS_AS(event.submit - cx::aggregated_event(profiles).submit, std::invalid_argument);
	profiles[0].task_id = 1;
	CHECK_THROWS_AS(cx::aggregated_event{profiles}, std::invalid_argument);
}

TEST_CASE("intervals between shared timestamps use each node's clock readings", "[profiling]") {
	const auto launch = [](const size_t index, const std::chrono::nanoseconds start, const std::chrono::nanoseconds end, const uint64_t raw_start,
	                        const uint64_t raw_end) {
		return cx::kernel_profile{.device_id = index,
		    .launch_index = index,
		    .kernel_submit_begin = host_time(start - 9ns),
		    .kernel_submit_end = host_time(start - 8ns),
		    .complete = host_time(end + 1ns),
		    .command_submit = device_time(start - 8ns),
		    .command_start = device_time(start),
		    .command_end = device_time(end),
		    .device_clock_correction = 0ns,
		    .raw_command_submit = raw_start - 10,
		    .raw_command_start = raw_start,
		    .raw_command_end = raw_end};
	};

	// Two submissions on two nodes. A recalibration in between moved the origin of node 1 by 50ns.
	std::vector<cx::event_profile> profiles(2);
	profiles[0].calibration.emplace().host_origin = 1000ns;
	profiles[1].calibration.emplace().host_origin = 2000ns;
	profiles[1].node_id = 1;
	for(auto& p : profiles) {
		p.submit = host_time(10ns);
		p.calibration->device_origin = 4980;
		p.kernels = {launch(0, 20ns, 60ns, 5000, 5040)};
		p.command_start = device_time(20ns);
		p.command_end = device_time(60ns);
	}
	const auto first = cx::aggregated_event(profiles);

	profiles[1].calibration->host_origin = 2050ns;
	for(auto& p : profiles) {
		p.task_id = 1;
		p.submit = host_time(110ns);
		// Two launches whose calibrated timestamps moved by another 7ns against the device clock.
		p.calibration->device_origin = 4973;
		p.kernels = {launch(0, 527ns, 727ns, 5500, 5700), launch(1, 627ns, 677ns, 5600, 5650)};
		p.command_start = device_time(527ns);
		p.command_end = device_time(727ns);
	}
	const auto second = cx::aggregated_event(profiles);

	CHECK(second.submit.values() == std::vector<std::optional<cx::host_timestamp>>{host_time(110ns), host_time(110ns)});
	CHECK((second.submit - first.submit).values() == std::vector<std::optional<std::chrono::nanoseconds>>{100ns, 150ns});
	CHECK((first.submit - second.submit).max() == -100ns);
	CHECK((second.command_start - first.command_end).values() == std::vector<std::optional<std::chrono::nanoseconds>>{460ns, 460ns});
	CHECK((second.command_end - second.command_start).min() == 200ns);

	// A converted timestamp is an estimate on the shared timeline and has no clock reading of its own.
	CHECK((second.command_start.to_host_time() - first.submit).min() == 517ns);
	CHECK((second.submit - first.command_end.to_host_time()).max() == 50ns);
}

TEST_CASE("a recalibration across counter zero preserves a launch correction", "[profiling]") {
	profiling_clock_mapping mapping;
	// The initial calibration places shared time zero five ticks before the unsigned counter wraps.
	mapping.calibration.emplace().device_origin = static_cast<uint64_t>(-5);
	cx::event_profile first;
	first.calibration = mapping.calibration;
	first.command_end = mapping.from_device(3);
	CHECK(first.command_end == device_time(8ns));

	mapping.calibration->device_origin = 2;
	cx::event_profile second;
	second.calibration = mapping.calibration;
	second.command_start = mapping.from_device(13) + 4ns;
	CHECK(second.command_start == device_time(15ns));
	const auto interval = cx::aggregated_event({second}).command_start - cx::aggregated_event({first}).command_end;
	CHECK(interval.min() == 14ns);
}

TEST_CASE("local clock readings are compared node by node", "[profiling]") {
	std::vector<cx::event_profile> profiles(3);
	for(size_t i = 0; i < profiles.size(); ++i) {
		profiles[i].node_id = i;
		profiles[i].submit = host_time(100ns * (i + 1));
		profiles[i].complete = *profiles[i].submit + 20ns;
		profiles[i].command_submit = device_time(1s * (i + 1));
		profiles[i].command_start = *profiles[i].command_submit + 1ns;
	}
	profiles[0].command_start.reset();
	const auto first = cx::aggregated_event(profiles);
	CHECK(first.submit.values()[2] == host_time(300ns));
	CHECK(first.submit.num_readings() == 3);
	CHECK(first.profiles()[1].command_start == device_time(2s + 1ns));

	// The clocks of different nodes, and the host and device clocks of one node, are unrelated.
	CHECK_THROWS_AS(first.submit.first(), std::logic_error);
	CHECK_THROWS_AS(first.command_start.last(), std::logic_error);
	CHECK_THROWS_AS(first.command_start.to_host_time(), std::logic_error);
	CHECK_THROWS_AS(first.profiles()[1].to_host_time(device_time(2s)), std::logic_error);

	CHECK((first.complete - first.submit).mean() == 20ns);
	const auto queued = first.command_start - first.command_submit;
	CHECK(queued.num_readings() == 2);
	CHECK(queued.median() == 1ns);

	for(auto& p : profiles) {
		++p.task_id;
		*p.submit += 33ns;
		*p.command_submit += 100ns;
		p.command_start = *p.command_submit + 2ns;
	}
	profiles[2].command_start.reset();
	const auto second = cx::aggregated_event(profiles);
	CHECK((second.submit - first.submit).mean() == 33ns);
	const auto intervals = second.command_start - first.command_start;
	CHECK(intervals.num_readings() == 1);
	CHECK(intervals.values()[1] == 101ns);
	CHECK((first.command_start - second.command_start).min() == -101ns);

	for(auto& p : profiles) {
		p.calibration.emplace();
	}
	CHECK_THROWS_AS(cx::aggregated_event(profiles).submit - first.submit, std::invalid_argument);
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "aggregation flushes lookahead without waiting for later work or inserting an epoch", "[profiling]") {
	std::promise<void> release;
	auto gate = release.get_future();
	cx::enable_profiling();
	queue q;
	cx::set_lookahead(q, cx::lookahead::infinite);
	q.wait();
	const auto epoch = runtime_testspy::get_latest_epoch_reached(runtime::get_instance());
	CHECK_THROWS_AS(cx::aggregate_event({}), std::logic_error);

	buffer<int, 1> buf(64);
	const auto write = submit_write(q, buf);
	CHECK_FALSE(write.try_get_profiling_info());
	const auto blocked = q.submit([&](handler& cgh) {
		accessor r{buf, cgh, access::all{}, read_only_host_task};
		cgh.host_task(on_master_node, [=, &gate] {
			(void)r;
			gate.wait_for(5s); // finite to avoid hanging on regression
		});
	});

	const auto writer = cx::aggregate_event(write);
	const auto premature = blocked.try_get_profiling_info();
	release.set_value();
	CHECK_FALSE(premature);
	CHECK(runtime_testspy::get_latest_epoch_reached(runtime::get_instance()) == epoch);
	REQUIRE(writer.profiles().size() == 1);
	CHECK(writer.command_submit.num_readings() == (has_profiled_launch(writer.profiles().front()) ? 1 : 0));
	CHECK(writer.complete.first() == write.try_get_profiling_info()->complete);
	const auto reader = cx::aggregate_event(blocked);
	CHECK(reader.host_task_end.num_readings() == 1);
	CHECK(reader.host_task_start.first() >= writer.kernel_submit_end.first());
	CHECK(runtime_testspy::get_latest_epoch_reached(runtime::get_instance()) == epoch);
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "a blocking query flushes lookahead and waits only for its own submission", "[profiling]") {
	std::promise<void> release;
	auto gate = release.get_future();
	cx::enable_profiling(cx::profiling_clock::local);
	queue q;
	cx::set_lookahead(q, cx::lookahead::infinite);
	q.wait();
	const auto epoch = runtime_testspy::get_latest_epoch_reached(runtime::get_instance());
	CHECK_THROWS_AS(cx::local_event{}.get_profiling_info(), std::logic_error);

	buffer<int, 1> buf(64);
	const auto write = submit_write(q, buf);
	const auto blocked = q.submit([&](handler& cgh) {
		accessor r{buf, cgh, access::all{}, read_only_host_task};
		cgh.host_task(on_master_node, [=, &gate] {
			(void)r;
			gate.wait_for(5s); // finite to avoid hanging on regression
		});
	});
	CHECK_FALSE(write.try_get_profiling_info());

	const auto info = write.get_profiling_info();
	const auto premature = blocked.try_get_profiling_info();
	release.set_value();
	CHECK_FALSE(premature);
	check_build_timestamps(info);
	CHECK(info.kernels.size() == runtime_testspy::get_num_local_devices(runtime::get_instance()));
	CHECK(info.complete == write.try_get_profiling_info()->complete);

	const auto reader = blocked.get_profiling_info();
	CHECK(reader.host_task_start >= info.kernel_submit_end);
	CHECK(reader.complete >= info.complete);
	CHECK(runtime_testspy::get_latest_epoch_reached(runtime::get_instance()) == epoch);

	// A completed profile needs neither the scheduler nor the application thread.
	CHECK(std::async(std::launch::async, [&] { return write.get_profiling_info().complete; }).get() == info.complete);
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "a batch aggregates several submissions in the requested order", "[profiling]") {
	cx::enable_profiling();
	queue q;
	cx::set_lookahead(q, cx::lookahead::infinite);
	buffer<int, 1> buf(64);
	const auto a = submit_write(q, buf);
	const auto b = submit_host_task(q);
	const auto c = submit_write(q, buf);
	CHECK_FALSE(c.try_get_profiling_info());

	const auto batch = cx::aggregate_events({c, a, b});
	REQUIRE(batch.size() == 3);
	const std::vector<cx::local_event> order{c, a, b};
	for(size_t i = 0; i < batch.size(); ++i) {
		const auto local = order[i].try_get_profiling_info();
		REQUIRE(local);
		REQUIRE(batch[i].profiles().size() == 1);
		CHECK(batch[i].profiles()[0].task_id == local->task_id);
		CHECK(batch[i].complete.first() == local->complete);
		CHECK(batch[i].profiles()[0].kernels.size() == local->kernels.size());
	}
	CHECK(batch[0].profiles()[0].task_id > batch[1].profiles()[0].task_id);
	CHECK(batch[2].host_task_end.num_readings() == 1);
	CHECK(batch[2].command_start.num_readings() == 0);
	// Each device executes the second write after the first, although launches on different devices can overlap.
	const auto elapsed = (batch[0].command_end - batch[1].command_start).min();
	CHECK(elapsed.has_value() == (has_profiled_launch(batch[0].profiles().front()) && has_profiled_launch(batch[1].profiles().front())));
	if(elapsed) { CHECK(*elapsed >= 0ns); }

	CHECK(cx::aggregate_events(order).size() == 3);
	CHECK(cx::aggregate_events({}).empty());
	CHECK_THROWS_AS(cx::aggregate_events({a, cx::local_event{}}), std::logic_error);
	CHECK(cx::aggregate_event(a).complete.first() == batch[1].complete.first());
}

TEST_CASE_METHOD(test_utils::profiling_fixture, "events retain the calibration in effect when submitted", "[profiling]") {
	cx::enable_profiling();
	queue q;
	cx::set_lookahead(q, cx::lookahead::infinite);
	buffer<int, 1> buf(128);
	const auto old = submit_write(q, buf);
	cx::recalibrate_profiling_clocks(q);
	const auto recent = submit_write(q, buf);
	const auto second = cx::aggregate_event(recent);
	const auto first = cx::aggregate_event(old);
	const auto& p = first.profiles()[0];
	const auto& r = second.profiles()[0];
	REQUIRE(p.calibration);
	REQUIRE(r.calibration);
	CHECK(p.calibration->host_origin == r.calibration->host_origin);
	CHECK(*r.submit - r.calibration->age >= *p.submit);
	CHECK(*p.submit - p.calibration->age <= *p.submit);
	CHECK((second.submit - first.submit).min() >= 0ns);
	CHECK(cx::aggregate_event(old).command_end.first() == first.command_end.first());
}

} // namespace celerity::detail
