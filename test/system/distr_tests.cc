#include "../test_utils.h"
#include "submission_profile.h"

#include <algorithm>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <libenvpp/env.hpp>

#include <mpi.h>

#include <celerity.h>


namespace celerity {
namespace detail {

	template <typename T>
	struct unknown_identity_maximum {
		T operator()(T a, T b) const { return a < b ? b : a; }
	};

	TEST_CASE_METHOD(test_utils::runtime_fixture, "simple reductions produce the expected results", "[reductions]") {
		size_t N = 1000;
		buffer<size_t, 1> sum_buf{{1}};
		buffer<size_t, 1> max_buf{{1}};

		queue q;
		const auto initialize_to_identity = sycl::property::reduction::initialize_to_identity{};

		q.submit([&](handler& cgh) {
			auto sum_r = reduction(sum_buf, cgh, sycl::plus<size_t>{}, initialize_to_identity);
			auto max_r = reduction(max_buf, cgh, size_t{0}, unknown_identity_maximum<size_t>{}, initialize_to_identity);
			cgh.parallel_for(range{N}, id{1}, sum_r, max_r, [=](celerity::item<1> item, auto& sum, auto& max) {
				sum += item.get_id(0);
				max.combine(item.get_id(0));
			});
		});

		q.submit([&](handler& cgh) {
			accessor sum_acc{sum_buf, cgh, celerity::access::all{}, celerity::read_only_host_task};
			accessor max_acc{max_buf, cgh, celerity::access::all{}, celerity::read_only_host_task};
			cgh.host_task(on_master_node, [=] {
				CHECK(sum_acc[0] == (N + 1) * (N / 2));
				CHECK(max_acc[0] == N);
			});
		});
	}

	// Regression test: The host -> device transfer previously caused an illegal nested sycl::queue::submit call which deadlocks
	// Distributed test, since the single-node case optimizes the reduction command away
	TEST_CASE_METHOD(test_utils::runtime_fixture, "reduction commands perform host -> device transfers if necessary", "[reductions]") {
		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }

		const int N = 1000;
		const int init = 42;
		buffer<int, 1> sum(&init, range{1});
		q.submit([&](handler& cgh) {
			cgh.parallel_for(
			    range{N}, reduction(sum, cgh, sycl::plus<int>{} /* don't initialize to identity */), [=](celerity::item<1> item, auto& sum) { sum += 1; });
		});

		q.submit([&](handler& cgh) {
			accessor acc{sum, cgh, celerity::access::all{}, celerity::read_only_host_task};
			cgh.host_task(on_master_node, [=] { CHECK(acc[0] == N + init); });
		});
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "multiple chained reductions produce correct results", "[reductions]") {
		queue q;

		const int N = 1000;

		buffer<int, 1> sum(range(1));
		q.submit([&](handler& cgh) {
			cgh.parallel_for(range{N}, reduction(sum, cgh, sycl::plus<int>{}, sycl::property::reduction::initialize_to_identity{}),
			    [=](celerity::item<1> item, auto& sum) { sum += 1; });
		});

		q.submit([&](handler& cgh) {
			cgh.parallel_for(
			    range{N}, reduction(sum, cgh, sycl::plus<int>{} /* include previous reduction result */), [=](celerity::item<1> item, auto& sum) { sum += 2; });
		});

		q.submit([&](handler& cgh) {
			accessor acc{sum, cgh, celerity::access::all{}, celerity::read_only_host_task};
			cgh.host_task(on_master_node, [=] { CHECK(acc[0] == 3 * N); });
		});
	}

	TEST_CASE_METHOD(
	    test_utils::runtime_fixture, "subsequently requiring reduction results on different subsets of nodes produces correct data flow", "[reductions]") {
		queue q;

		const int N = 1000;

		buffer<int, 1> sum(range(1));
		q.submit([&](handler& cgh) {
			cgh.parallel_for(range{N}, reduction(sum, cgh, sycl::plus<int>{}, sycl::property::reduction::initialize_to_identity{}),
			    [=](celerity::item<1> item, auto& sum) { sum += static_cast<int>(item.get_linear_id()); });
		});

		const int expected = (N - 1) * N / 2;

		q.submit([&](handler& cgh) {
			accessor acc{sum, cgh, celerity::access::all{}, celerity::read_only_host_task};
			cgh.host_task(on_master_node, [=] { CHECK(acc[0] == expected); });
		});

		q.submit([&](handler& cgh) {
			accessor acc{sum, cgh, celerity::access::all{}, celerity::read_only_host_task};
			cgh.host_task(experimental::collective, [=](experimental::collective_partition p) {
				INFO("Node " << p.get_node_index());
				CHECK(acc[0] == expected);
			});
		});
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "runtime-shutdown graph printing works in the presence of a finished reduction",
	    "[reductions][print_graph][smoke-test]") //
	{
		env::scoped_test_environment test_env(print_graphs_env_setting);

		runtime::init(nullptr, nullptr); // init runtime explicitly so we can use runtime_testspy

		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }

		const bool is_node_0 = runtime_testspy::get_local_nid(runtime::get_instance()) == 0; // runtime instance is gone after queue destruction

		{
			queue q;
			buffer<int, 1> sum(range(1));
			q.submit([&](handler& cgh) {
				cgh.parallel_for(range{100}, reduction(sum, cgh, sycl::plus<int>{}, sycl::property::reduction::initialize_to_identity{}),
				    [](celerity::item<1> item, auto& sum) {});
			});
			q.submit([&](handler& cgh) {
				accessor acc{sum, cgh, celerity::access::all{}, celerity::read_only_host_task};
				cgh.host_task(on_master_node, [=] { (void)acc; });
			});
		}

		// shutdown runtime manually to print the graph
		runtime::shutdown();

		if(is_node_0) { // We log graphs only on node 0
			CHECK(test_utils::log_contains_substring(log_level::info, "digraph G{label=<Command Graph>"));
			CHECK(test_utils::log_contains_substring(log_level::info, "(R1) <b>await push</b>"));
			CHECK(test_utils::log_contains_substring(log_level::info, "<b>reduction</b> R1<br/> B0 {[0,0,0] - [1,1,1]}"));
		}
	}

	template <int Dims>
	class kernel_name_nd_geometry;

	// This should be a template, but the ComputeCpp compiler segfaults if DataT of a buffer is a template type
	struct geometry {
		struct {
			size_t group_linear_id = 0;
			range<3> group_range = zeros;
			id<3> local_id;
			size_t local_linear_id = 0;
			range<3> local_range = zeros;
			id<3> global_id;
			size_t global_linear_id = 0;
			range<3> global_range = zeros;
		} item;
		struct {
			id<3> group_id;
			size_t group_linear_id = 0;
			range<3> group_range = zeros;
			id<3> local_id;
			size_t local_linear_id = 0;
			range<3> local_range = zeros;
		} group;
	};

	template <int Dims>
	class dimension_runtime_fixture : public test_utils::runtime_fixture {};

	TEMPLATE_TEST_CASE_METHOD_SIG(
	    dimension_runtime_fixture, "nd_item and group return correct execution space geometry", "[item]", ((int Dims), Dims), 1, 2, 3) {
		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }

		// Note: We assume a local range size of 165 here, this may not be supported by all devices.

		const auto global_range = test_utils::truncate_range<Dims>({num_nodes * 4 * 3, 3 * 5, 2 * 11});
		const auto local_range = test_utils::truncate_range<Dims>({3, 5, 11});
		const auto group_range = global_range / local_range;

		buffer<geometry, Dims> geo(global_range);

		q.submit([&](handler& cgh) {
			accessor g{geo, cgh, celerity::access::one_to_one{}, write_only, no_init};
			cgh.parallel_for<kernel_name_nd_geometry<Dims>>(celerity::nd_range{global_range, local_range}, [=](nd_item<Dims> item) {
				auto group = item.get_group();
				g[item.get_global_id()] = geometry{//
				    {item.get_group_linear_id(), range_cast<3>(item.get_group_range()), id_cast<3>(item.get_local_id()), item.get_local_linear_id(),
				        range_cast<3>(item.get_local_range()), id_cast<3>(item.get_global_id()), item.get_global_linear_id(),
				        range_cast<3>(item.get_global_range())},
				    {id_cast<3>(group.get_group_id()), group.get_group_linear_id(), range_cast<3>(group.get_group_range()), id_cast<3>(group.get_local_id()),
				        group.get_local_linear_id(), range_cast<3>(group.get_local_range())}};
			});
		});

		q.submit([&](handler& cgh) {
			accessor g{geo, cgh, celerity::access::all{}, read_only_host_task};
			cgh.host_task(on_master_node, [=] {
				for(size_t global_linear_id = 0; global_linear_id < global_range.size(); ++global_linear_id) {
					id<Dims> global_id;
					{
						size_t relative = global_linear_id;
						for(int nd = 0; nd < Dims; ++nd) {
							const int d = Dims - 1 - nd;
							global_id[d] = relative % global_range[d];
							relative /= global_range[d];
						}
					}
					auto group_id = global_id / local_range;
					auto local_id = global_id % local_range;
					auto local_linear_id = get_linear_index(local_range, local_id);
					auto group_linear_id = get_linear_index(group_range, group_id);

					REQUIRE_LOOP(g[global_id].item.group_linear_id == group_linear_id);
					REQUIRE_LOOP(range_cast<Dims>(g[global_id].item.group_range) == group_range);
					REQUIRE_LOOP(id_cast<Dims>(g[global_id].item.local_id) == local_id);
					REQUIRE_LOOP(g[global_id].item.local_linear_id == local_linear_id);
					REQUIRE_LOOP(range_cast<Dims>(g[global_id].item.local_range) == local_range);
					REQUIRE_LOOP(id_cast<Dims>(g[global_id].item.global_id) == global_id);
					REQUIRE_LOOP(g[global_id].item.global_linear_id == global_linear_id);
					REQUIRE_LOOP(range_cast<Dims>(g[global_id].item.global_range) == global_range);
					REQUIRE_LOOP(id_cast<Dims>(g[global_id].group.group_id) == group_id);
					REQUIRE_LOOP(g[global_id].group.group_linear_id == group_linear_id);
					REQUIRE_LOOP(range_cast<Dims>(g[global_id].group.group_range) == group_range);
					REQUIRE_LOOP(id_cast<Dims>(g[global_id].group.local_id) == local_id);
					REQUIRE_LOOP(g[global_id].group.local_linear_id == local_linear_id);
					REQUIRE_LOOP(range_cast<Dims>(g[global_id].group.local_range) == local_range);
				}
			});
		});
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "generating same task graph on different nodes", "[task-graph]") {
		env::scoped_test_environment tenv(print_graphs_env_setting);
		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }

		constexpr int N = 1000;

		buffer<int, 1> buff_a(N);
		q.submit([&](handler& cgh) {
			accessor write_a{buff_a, cgh, celerity::access::one_to_one{}, celerity::write_only, celerity::no_init};
			cgh.parallel_for(range<1>{N}, [=](celerity::item<1> item) { (void)write_a; });
		});

		buffer<int, 1> buff_b(N);
		q.submit([&](handler& cgh) {
			accessor write_b{buff_b, cgh, celerity::access::one_to_one{}, celerity::write_only, celerity::no_init};
			cgh.parallel_for(range<1>{N}, [=](celerity::item<1> item) { (void)write_b; });
		});

		q.submit([&](handler& cgh) {
			accessor read_write_a{buff_a, cgh, celerity::access::one_to_one{}, celerity::read_write};
			cgh.parallel_for(range<1>{N}, [=](celerity::item<1> item) { (void)read_write_a; });
		});

		q.submit([&](handler& cgh) {
			accessor read_write_a{buff_a, cgh, celerity::access::one_to_one{}, celerity::read_write};
			accessor read_write_b{buff_b, cgh, celerity::access::one_to_one{}, celerity::read_write};
			cgh.parallel_for(range<1>{N}, [=](celerity::item<1> item) {
				(void)read_write_a;
				(void)read_write_b;
			});
		});

		q.submit([&](handler& cgh) {
			accessor write_a{buff_a, cgh, celerity::access::one_to_one{}, celerity::write_only, celerity::no_init};
			cgh.parallel_for(range<1>{N}, [=](celerity::item<1> item) { (void)write_a; });
		});

		q.wait();

		int global_rank;
		MPI_Comm_rank(MPI_COMM_WORLD, &global_rank);

		MPI_Group world_group;
		MPI_Comm_group(MPI_COMM_WORLD, &world_group);

		MPI_Comm test_communicator;
		MPI_Comm_create(MPI_COMM_WORLD, world_group, &test_communicator);

		const auto graph_str = runtime_testspy::print_task_graph(runtime::get_instance());
		const int graph_str_length = static_cast<int>(graph_str.length());
		REQUIRE(graph_str_length > 0);

		if(global_rank == 1) {
			MPI_Send(&graph_str_length, 1, MPI_INT, 0, 0, test_communicator);
			MPI_Send(graph_str.c_str(), graph_str_length, MPI_BYTE, 0, 0, test_communicator);
		} else if(global_rank == 0) {
			int rec_graph_str_length = 0;
			MPI_Recv(&rec_graph_str_length, 1, MPI_INT, 1, 0, test_communicator, MPI_STATUS_IGNORE);
			CHECK(rec_graph_str_length == graph_str_length);
			std::string received_graph(rec_graph_str_length, 'X');
			MPI_Recv(received_graph.data(), rec_graph_str_length, MPI_BYTE, 1, 0, test_communicator, MPI_STATUS_IGNORE);
			CHECK(received_graph == graph_str);
		}
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "nodes do not receive commands for empty chunks", "[command-graph]") {
		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }

		buffer<float, 2> buf{{1, 100}};

		const auto chunk_check_rm = [buf_range = buf.get_range()](const chunk<2>& chnk) {
			CHECK(chnk.range == buf_range);
			return celerity::access::one_to_one{}(chnk);
		};

		q.submit([&](handler& cgh) {
			accessor acc{buf, cgh, chunk_check_rm, write_only, no_init};
			// The kernel has a size of 1 in dimension 0, so it will not be split into
			// more than one chunk (assuming current naive split behavior).
			cgh.parallel_for(buf.get_range(), [=](item<2> it) { acc[it] = 0; });
		});
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "fences transfer data correctly between nodes", "[fence]") {
		buffer<int, 3> buf{{5, 4, 7}}; // Use an oddly-sized buffer to test the buffer subrange extraction logic
		experimental::host_object<int> obj;

		queue q;
		q.submit([&](handler& cgh) {
			experimental::side_effect eff{obj, cgh};
			cgh.host_task(experimental::collective, [=](experimental::collective_partition p) { *eff = static_cast<int>(p.get_node_index()); });
		});
		q.submit([&](handler& cgh) {
			accessor acc{buf, cgh, celerity::access::all{}, write_only_host_task, no_init};
			cgh.host_task(on_master_node, [=] { acc[{1, 2, 3}] = 42; });
		});

		const auto gathered_from_master = q.fence(buf, subrange<3>({1, 2, 3}, {1, 1, 1})).get();
		const auto host_rank = q.fence(obj).get();

		REQUIRE(gathered_from_master.get_range() == range<3>{1, 1, 1});
		CHECK(gathered_from_master[0][0][0] == 42);

		int global_rank = -1;
		MPI_Comm_rank(MPI_COMM_WORLD, &global_rank);
		CHECK(host_rank == global_rank);
	}

	TEST_CASE_METHOD(test_utils::mpi_fixture, "command graph can be collected across distributed nodes", "[print_graph]") {
		int num_nodes = -1;
		int local_nid = -1;
		MPI_Comm_size(MPI_COMM_WORLD, &num_nodes);
		MPI_Comm_rank(MPI_COMM_WORLD, &local_nid);
		if(num_nodes != 2) { SKIP("can only perform this test when invoked for exactly 2 participating nodes"); }

		const std::string my_cdag = local_nid == 0 //
		                                ? "digraph G{label=<Command Graph>;pad=0.2;subgraph cluster_id_0_0{label=<l>;id_0_0[label=<C0 on N0>;shape=box];}}"
		                                : "digraph G{label=<Command Graph>;pad=0.2;subgraph cluster_id_1_0{label=<l>;id_1_0[label=<C0 on N1>;shape=box];}}";
		const auto combined_cdag = gather_command_graph(my_cdag, static_cast<size_t>(num_nodes), static_cast<node_id>(local_nid));

		if(local_nid == 0) {
			const auto expected = "digraph G{label=<Command Graph>;pad=0.2;subgraph cluster_id_0_0{label=<l>;id_0_0[label=<C0 on N0>;shape=box];}subgraph "
			                      "cluster_id_1_0{label=<l>;id_1_0[label=<C0 on N1>;shape=box];}}";
			CHECK(combined_cdag == expected);
		}
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "runtime logs errors on overlapping writes between commands iff access pattern diagnostics are enabled",
	    "[runtime][diagnostics]") //
	{
		test_utils::allow_max_log_level(detail::log_level::err);

		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }

		buffer<int, 1> buf(1);

		SECTION("in distributed device kernels") {
			q.submit([&](handler& cgh) {
				accessor acc(buf, cgh, celerity::access::all(), write_only, no_init);
				cgh.parallel_for(range(num_nodes), [=](item<1>) { (void)acc; });
			});
		}

		SECTION("in collective host tasks") {
			q.submit([&](handler& cgh) {
				accessor acc(buf, cgh, celerity::access::all(), write_only_host_task, no_init);
				cgh.host_task(celerity::experimental::collective, [=](experimental::collective_partition) { (void)acc; });
			});
		}

		q.wait();

		const auto error_message = "has overlapping writes between multiple nodes in B0 {[0,0,0] - [1,1,1]}. Choose a non-overlapping range mapper for this "
		                           "write access or constrain the split via experimental::constrain_split to make the access non-overlapping.";
		CHECK(test_utils::log_contains_substring(log_level::err, error_message) == CELERITY_ACCESS_PATTERN_DIAGNOSTICS);
	}

	TEST_CASE_METHOD(test_utils::runtime_fixture, "buffer transfers are performed correctly on transposed access patterns", "[runtime]") {
		const bool oversubscribed_producer = GENERATE(values<int>({false, true}));
		const bool oversubscribed_consumer = GENERATE(values<int>({false, true}));
		CAPTURE(oversubscribed_producer, oversubscribed_consumer);

		// This test covers split/await-receive operations. Assumes a 1d split along dim0.
		queue q;

		// 1. Write with row/col transposed access, such that each device owns a column of data.
		buffer<id<2>, 2> transposed_buf(range(1024, 1024));
		q.submit([&](handler& cgh) {
			const auto transposed = [](const celerity::chunk<2> in) -> subrange<2> { return {{in.offset[1], in.offset[0]}, {in.range[1], in.range[0]}}; };
			accessor acc(transposed_buf, cgh, transposed, write_only, no_init);
			if(oversubscribed_producer) { experimental::hint(cgh, experimental::hints::oversubscribe(2)); }
			cgh.parallel_for(transposed_buf.get_range(), [=](item<2> item) {
				const id transposed_id(item[1], item[0]);
				acc[transposed_id] = transposed_id;
			});
		});

		// 2. Read with 1:1 access such that each device must collect one row of data. On a multi-device system this will generate a split_receive_instruction,
		// since it is not known on the consumer side how the producer will subdivide its pushes.
		buffer<id<2>, 2> copy_buf(transposed_buf.get_range());
		q.submit([&](handler& cgh) {
			accessor acc_in(transposed_buf, cgh, celerity::access::one_to_one(), read_only);
			accessor acc_out(copy_buf, cgh, celerity::access::one_to_one(), write_only, no_init);
			if(oversubscribed_consumer) { experimental::hint(cgh, experimental::hints::oversubscribe(2)); }
			cgh.parallel_for(copy_buf.get_range(), [=](item<2> item) { acc_out[item] = acc_in[item]; });
		});

		// 3. Verify the result
		auto result = q.fence(copy_buf).get();
		experimental::for_each_item(copy_buf.get_range(), [&](const item<2>& item) {
			REQUIRE_LOOP(result[item] == item.get_id()); //
		});
	}

	TEST_CASE_METHOD(test_utils::profiling_fixture, "a local profiling wait on an idle node releases sends for earlier tasks", "[profiling]") {
		namespace cx = experimental;
		cx::enable_profiling(cx::profiling_clock::local);
		queue q;
		auto& rt = runtime::get_instance();
		if(runtime_testspy::get_num_nodes(rt) < 2) { SKIP("Test needs at least 2 participating nodes"); }
		cx::set_lookahead(q, cx::lookahead::infinite);

		buffer<int, 1> data(256);
		buffer<int, 1> result(1);
		q.submit([&](handler& cgh) {
			accessor out{data, cgh, access::one_to_one{}, write_only, no_init};
			cgh.parallel_for(data.get_range(), [=](item<1> i) { out[i] = 2; });
		});
		q.submit([&](handler& cgh) {
			accessor in{data, cgh, access::all{}, read_only_host_task};
			accessor out{result, cgh, access::all{}, write_only_host_task, no_init};
			cgh.host_task(on_master_node, [=] { out[0] = in[0] + in[255]; });
		});
		int value = 0;
		const auto last = q.submit([&](handler& cgh) {
			accessor in{result, cgh, access::all{}, read_only_host_task};
			cgh.host_task(on_master_node, [=, &value] { value = in[0]; });
		});

		// Let the scheduler see all submissions before querying. Only node zero has a command for the final task.
		auto& schdlr = runtime_testspy::get_schdlr(rt);
		scheduler_testspy::inspect_thread(schdlr, [](const auto&) {});
		CHECK_FALSE(last.try_get_profiling_info());
		const auto local = last.get_profiling_info();
		if(local.node_id == 0) {
			CHECK(value == 4);
		} else {
			CHECK_FALSE(local.instruction_build_begin);
			const auto has_send = scheduler_testspy::inspect_thread(schdlr, [](const auto& state) {
				return graph_testspy::find_node_if(*state.idag, [](const instruction& instr) { return utils::isa<send_instruction>(&instr); }) != nullptr;
			});
			CHECK(has_send);
			if(!has_send) { cx::flush(q); } // Avoid hanging the other nodes on regression.
		}
		CHECK(cx::aggregate_event(last).host_task_end.num_readings() == 1);
	}

	TEST_CASE_METHOD(test_utils::profiling_fixture, "profiling includes send-only and idle nodes", "[profiling]") {
		namespace cx = experimental;
		const auto clock = GENERATE(cx::profiling_clock::shared, cx::profiling_clock::local);
		cx::enable_profiling(clock);
		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		const auto nid = runtime_testspy::get_local_nid(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }
		cx::set_lookahead(q, cx::lookahead::infinite);

		buffer<int, 1> buf(256);
		const auto writer = q.submit([&](handler& cgh) {
			accessor w{buf, cgh, access::one_to_one{}, write_only, no_init};
			cx::hint(cgh, cx::hints::oversubscribe{2});
			cgh.parallel_for(buf.get_range(), [=](item<1> i) { w[i] = 17; });
		});
		const auto reader = q.submit([&](handler& cgh) {
			accessor r{buf, cgh, access::all{}, read_only_host_task};
			cgh.host_task(on_master_node, [=] { (void)r; });
		});
		const auto host = q.submit([](handler& cgh) { cgh.host_task(on_master_node, [] {}); });
		const auto reads = cx::aggregate_event(reader);
		if(clock == cx::profiling_clock::shared) { cx::recalibrate_profiling_clocks(q); }
		const auto writes = cx::aggregate_event(writer);
		const auto hosts = cx::aggregate_event(host);
		const auto local = writer.try_get_profiling_info();
		REQUIRE(local);
		REQUIRE(writes.profiles().size() == num_nodes);
		CHECK(writes.profiles()[nid].complete == local->complete);
		if(local->calibration) {
			REQUIRE(writes.profiles()[nid].calibration);
			CHECK(writes.profiles()[nid].calibration->device_origin == local->calibration->device_origin);
		}
		const size_t timed_nodes = std::count_if(writes.profiles().begin(), writes.profiles().end(),
		    [](const auto& p) { return std::any_of(p.kernels.begin(), p.kernels.end(), [](const auto& k) { return k.command_start.has_value(); }); });
		CHECK(writes.command_submit.num_readings() == timed_nodes);
		CHECK(writes.command_start.num_readings() == timed_nodes);
		CHECK(writes.network_begin.num_readings() == 0);
		CHECK(writes.command_end.num_readings() == timed_nodes);
		REQUIRE(writes.profiles()[nid].kernels.size() == local->kernels.size());
		for(size_t i = 0; i < local->kernels.size(); ++i) {
			const auto& k = writes.profiles()[nid].kernels[i];
			const auto& actual = local->kernels[i];
			const bool timed = runtime_testspy::device_supports_profiling(runtime::get_instance(), actual.device_id);
			CHECK(actual.command_submit.has_value() == timed);
			CHECK(actual.command_start.has_value() == timed);
			CHECK(actual.command_end.has_value() == timed);
			CHECK(k.device_id == actual.device_id);
			CHECK(k.launch_index == actual.launch_index);
			CHECK(k.kernel_submit_begin == actual.kernel_submit_begin);
			CHECK(k.kernel_submit_end == actual.kernel_submit_end);
			CHECK(k.complete == actual.complete);
			CHECK(k.device_clock_correction == actual.device_clock_correction);
			CHECK(k.command_submit == actual.command_submit);
			CHECK(k.command_start == actual.command_start);
			CHECK(k.command_end == actual.command_end);
			CHECK(k.raw_command_submit == actual.raw_command_submit);
			CHECK(k.raw_command_start == actual.raw_command_start);
			CHECK(k.raw_command_end == actual.raw_command_end);
		}
		CHECK(reads.complete.num_readings() == num_nodes);
		CHECK(reads.network_begin.num_readings() == num_nodes);
		CHECK(reads.network_end.num_readings() == num_nodes);
		CHECK(reads.host_task_start.num_readings() == 1);
		CHECK(reads.host_task_end.values()[0].has_value());
		CHECK(reads.command_submit.num_readings() == 0);
		for(size_t i = 0; i < num_nodes; ++i) {
			const auto& p = reads.profiles()[i];
			CHECK(p.node_id == i);
			CHECK(p.task_id == reads.profiles()[0].task_id);
			CHECK(p.calibration.has_value() == (clock == cx::profiling_clock::shared));
			CHECK(p.transfer_begin <= p.network_begin);
			CHECK(p.network_begin <= p.network_end);
			CHECK(p.network_end <= p.transfer_end);
			CHECK(p.transfer_end <= p.complete);
			CHECK(p.kernels.empty());
			CHECK(writes.profiles()[i].kernels.size() >= 2);
		}
		CHECK(hosts.submit.num_readings() == num_nodes);
		CHECK(hosts.command_build_end.num_readings() == num_nodes);
		CHECK(hosts.instruction_build_end.num_readings() == 1);
		CHECK(hosts.host_task_start.num_readings() == 1);
		CHECK(hosts.transfer_begin.num_readings() == 0);
		CHECK(hosts.complete.num_readings() == num_nodes);
		CHECK((hosts.host_task_end - reads.host_task_end).num_readings() == 1);
		CHECK((reads.network_end - writes.kernel_submit_begin).num_readings() == num_nodes);

		// A batch returns the same profiles as individual aggregations, and also waits for submissions that are still held back.
		const auto late = q.submit([](handler& cgh) { cgh.host_task(experimental::collective, [](experimental::collective_partition) {}); });
		const auto batch = cx::aggregate_events({host, late, writer, reader});
		REQUIRE(batch.size() == 4);
		const std::vector<const cx::aggregated_event*> individual{&hosts, nullptr, &writes, &reads};
		for(size_t e = 0; e < batch.size(); ++e) {
			REQUIRE(batch[e].profiles().size() == num_nodes);
			for(size_t i = 0; i < num_nodes; ++i) {
				const auto& p = batch[e].profiles()[i];
				CHECK(p.node_id == i);
				if(individual[e] == nullptr) continue;
				const auto& expected = individual[e]->profiles()[i];
				CHECK(p.task_id == expected.task_id);
				CHECK(p.submit == expected.submit);
				CHECK(p.complete == expected.complete);
				CHECK(p.command_end == expected.command_end);
				CHECK(p.network_end == expected.network_end);
				REQUIRE(p.kernels.size() == expected.kernels.size());
				if(!p.kernels.empty()) { CHECK(p.kernels.back().raw_command_end == expected.kernels.back().raw_command_end); }
			}
		}
		CHECK(batch[1].host_task_end.num_readings() == num_nodes);
		CHECK(batch[1].profiles()[0].task_id > hosts.profiles()[0].task_id);
		CHECK(cx::aggregate_events({}).empty());
	}

	TEST_CASE_METHOD(test_utils::profiling_fixture, "profiling tracks split receives and reductions on the consuming submission", "[profiling]") {
		namespace cx = experimental;
		cx::enable_profiling();
		queue q;
		const auto num_nodes = runtime_testspy::get_num_nodes(runtime::get_instance());
		if(num_nodes < 2) { SKIP("Test needs at least 2 participating nodes"); }
		buffer<int, 2> buf(range(64, 64));
		buffer<int, 1> sum(1);
		q.submit([&](handler& cgh) {
			const auto transposed = [](const chunk<2> in) -> subrange<2> { return {{in.offset[1], in.offset[0]}, {in.range[1], in.range[0]}}; };
			accessor w{buf, cgh, transposed, write_only, no_init};
			cgh.parallel_for(buf.get_range(), [=](item<2> i) { w[{i[1], i[0]}] = 1; });
		});
		const auto reduce = q.submit([&](handler& cgh) {
			accessor r{buf, cgh, access::one_to_one{}, read_only};
			cgh.parallel_for(
			    buf.get_range(), reduction(sum, cgh, sycl::plus<int>{}, property::reduction::initialize_to_identity{}), [=](item<2> i, auto& s) { s += r[i]; });
		});
		const auto read = q.submit([&](handler& cgh) {
			accessor r{sum, cgh, access::all{}, read_only_host_task};
			cgh.host_task(on_master_node, [=] { (void)r; });
		});
		const auto reduced = cx::aggregate_event(reduce);
		const auto gathered = cx::aggregate_event(read);
		CHECK(reduced.network_begin.num_readings() == num_nodes);
		CHECK(reduced.network_end.num_readings() == num_nodes);
		CHECK(gathered.network_begin.num_readings() == num_nodes);
		CHECK(gathered.network_end.num_readings() == num_nodes);
		CHECK(gathered.host_task_start.num_readings() == 1);
		CHECK(gathered.command_submit.num_readings() == 0);
		CHECK(q.fence(sum).get()[0] == 64 * 64);
	}

	TEST_CASE_METHOD(test_utils::profiling_fixture, "all nodes reject mismatched or empty events and can continue profiling", "[profiling]") {
		namespace cx = experimental;
		int num_ranks = 0;
		int rank = 0;
		MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		if(num_ranks < 2) {
			queue q;
			SKIP("Test needs at least 2 participating nodes");
		}

		// The runtime does not start anywhere unless all nodes agree, so no node is left waiting in a collective operation.
		const auto mismatch = GENERATE(values<std::pair<int, int>>({{0, 1}, {1, 2}, {0, 2}}));
		const auto request = [&](const int selection) {
			if(selection == 1) { cx::enable_profiling(cx::profiling_clock::shared); }
			if(selection == 2) { cx::enable_profiling(cx::profiling_clock::local); }
		};
		request(rank == 0 ? mismatch.first : mismatch.second);
		CHECK_THROWS_AS(runtime::init(nullptr, nullptr), std::logic_error);
		CHECK_FALSE(runtime::has_instance());

		cx::enable_profiling(cx::profiling_clock::local);
		queue q;
		auto& rt = runtime::get_instance();
		const auto nid = runtime_testspy::get_local_nid(rt);
		const auto a = q.submit([](handler& cgh) { cgh.host_task(on_master_node, [] {}); });
		const auto b = q.submit([](handler& cgh) { cgh.host_task(on_master_node, [] {}); });
		CHECK_THROWS_AS(cx::aggregate_event(nid == 0 ? a : b), std::logic_error);
		CHECK_THROWS_AS(cx::aggregate_event(nid == 0 ? a : cx::local_event{}), std::logic_error);
		const std::vector<cx::local_event> forward{a, b};
		const std::vector<cx::local_event> reverse{b, a};
		const std::vector<cx::local_event> single{a};
		CHECK_THROWS_AS(cx::aggregate_events(nid == 0 ? forward : reverse), std::logic_error);
		CHECK_THROWS_AS(cx::aggregate_events(nid == 0 ? forward : single), std::logic_error);
		CHECK_THROWS_AS(cx::aggregate_events(nid == 0 ? single : std::vector<cx::local_event>{}), std::logic_error);
		CHECK(cx::aggregate_events(reverse).size() == 2);
		// If a single node fails to extract its SYCL timestamps, the other nodes must also return from the collective.
		const auto failed = rt.begin_profiling();
		if(nid == 0) { failed->kernels.emplace_back().event = make_complete_event(); }
		failed->all_batches_received = true;
		failed->complete_if_ready();
		CHECK_THROWS_AS(rt.aggregate_events(std::vector{failed}), std::runtime_error);
		CHECK(cx::aggregate_event(a).host_task_end.num_readings() == 1);
	}

} // namespace detail
} // namespace celerity
