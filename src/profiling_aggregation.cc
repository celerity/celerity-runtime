#include "profiling.h"

#include "profiling_session.h"
#include "runtime.h"
#include "submission_profile.h"
#include "version.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if CELERITY_ENABLE_MPI
#include <mpi.h>
#endif


namespace celerity {
namespace {

	using ns = std::chrono::nanoseconds;
	using experimental::device_timestamp;
	using experimental::host_timestamp;

	// Use the same field order for reading columns of node profiles and for exchanging them over MPI.
	template <typename Host, typename Device>
	constexpr auto host_members() {
		using fields = experimental::event_timestamps<Host, Device>;
		return std::array{&fields::submit, &fields::task_build_begin, &fields::task_build_end, &fields::command_build_begin, &fields::command_build_end,
		    &fields::instruction_build_begin, &fields::instruction_build_end, &fields::copy_begin, &fields::copy_end, &fields::network_begin,
		    &fields::network_end, &fields::transfer_begin, &fields::transfer_end, &fields::kernel_submit_begin, &fields::kernel_submit_end,
		    &fields::host_task_start, &fields::host_task_end, &fields::complete};
	}

	template <typename Host, typename Device>
	constexpr auto device_members() {
		using fields = experimental::event_timestamps<Host, Device>;
		return std::array{&fields::command_submit, &fields::command_start, &fields::command_end};
	}

	// A timestamp that is added to event_timestamps but not to these lists would silently be missing from all aggregates.
	template <typename Members>
	constexpr bool all_distinct(const Members& members) {
		for(size_t i = 0; i < members.size(); ++i) {
			for(size_t j = i + 1; j < members.size(); ++j) {
				if(members[i] == members[j]) return false;
			}
		}
		return true;
	}
	struct host_byte {
		char value;
	};
	struct device_byte {
		char value;
	};
	static_assert(sizeof(experimental::event_timestamps<host_byte, device_byte>)
	                      == host_members<host_byte, device_byte>().size() + device_members<host_byte, device_byte>().size()
	                  && all_distinct(host_members<host_byte, device_byte>()) && all_distinct(device_members<host_byte, device_byte>()),
	    "host_members() and device_members() must list every member of event_timestamps exactly once");

	constexpr auto host_fields = host_members<std::optional<host_timestamp>, std::optional<device_timestamp>>();
	constexpr auto device_fields = device_members<std::optional<host_timestamp>, std::optional<device_timestamp>>();

	// Undo only the change of origin. The local profile has already reconciled each launch and chosen the endpoints of the window.
	ns on_node_clock(const host_timestamp time, const experimental::clock_calibration& calibration) {
		return time.time_since_epoch() + calibration.host_origin;
	}

	ns on_node_clock(const device_timestamp time, const experimental::clock_calibration& calibration) {
		return ns(static_cast<ns::rep>(static_cast<uint64_t>(time.time_since_epoch().count()) + calibration.device_origin));
	}

	template <typename Range, typename Project = std::identity>
	size_t count_present(const Range& values, const Project project = {}) {
		return std::count_if(values.begin(), values.end(), [&](const auto& v) { return project(v).has_value(); });
	}

	template <typename Range, typename Before, typename Project = std::identity>
	auto extremum(const Range& values, const Before before, const Project project = {}) {
		std::remove_cvref_t<decltype(project(values.front()))> selected;
		for(const auto& value : values) {
			const auto& v = project(value);
			if(v && (!selected || before(*v, *selected))) { selected = v; }
		}
		return selected;
	}

} // namespace

namespace detail {

	// Keep one copy of each node profile. Only an explicit request for a column's values needs a contiguous vector.
	struct aggregate_data {
		explicit aggregate_data(std::vector<experimental::event_profile> profiles) : profiles(std::move(profiles)) {}

		template <typename Timestamp>
		struct column_cache {
			std::once_flag once;
			std::vector<std::optional<Timestamp>> values;
		};

		const std::vector<experimental::event_profile> profiles;
		// Converted device columns follow the regular host columns on the host timeline.
		mutable std::array<column_cache<host_timestamp>, host_fields.size() + device_fields.size()> host;
		mutable std::array<column_cache<device_timestamp>, device_fields.size()> device;
	};

} // namespace detail

namespace experimental {

	namespace {
		const std::vector<event_profile>& node_profiles(const std::shared_ptr<const detail::aggregate_data>& data) {
			static const std::vector<event_profile> empty;
			return data ? data->profiles : empty;
		}
	} // namespace

	size_t aggregate_duration::num_readings() const { return count_present(m_values); }

	std::optional<ns> aggregate_duration::min() const { return extremum(m_values, std::less{}); }

	std::optional<ns> aggregate_duration::max() const { return extremum(m_values, std::greater{}); }

	std::optional<aggregate_duration::average_duration> aggregate_duration::mean() const {
		long double sum = 0;
		size_t n = 0;
		for(const auto& t : m_values) {
			if(t) {
				sum += t->count();
				++n;
			}
		}
		if(n == 0) return std::nullopt;
		return average_duration(sum / n);
	}

	std::optional<aggregate_duration::average_duration> aggregate_duration::median() const {
		std::vector<ns> present;
		present.reserve(m_values.size());
		for(const auto& t : m_values) {
			if(t) { present.push_back(*t); }
		}
		if(present.empty()) return std::nullopt;
		const auto middle = present.begin() + std::ssize(present) / 2;
		std::nth_element(present.begin(), middle, present.end());
		if(present.size() % 2 == 1) return *middle;
		const auto lower = *std::max_element(present.begin(), middle);
		return (average_duration(lower) + average_duration(*middle)) / 2;
	}

	template <typename Timestamp>
	bool aggregate_timestamp<Timestamp>::is_shared() const {
		return m_data && m_data->profiles.front().calibration.has_value();
	}

	template <typename Timestamp>
	bool aggregate_timestamp<Timestamp>::is_converted() const {
		return std::same_as<Timestamp, host_timestamp> && m_column >= host_fields.size();
	}

	template <typename Timestamp>
	auto aggregate_timestamp<Timestamp>::projection() const {
		return [this](const event_profile& p) -> std::optional<Timestamp> {
			if constexpr(std::same_as<Timestamp, device_timestamp>) {
				return p.*device_fields[m_column];
			} else {
				if(!is_converted()) return p.*host_fields[m_column];
				const auto& time = p.*device_fields[m_column - host_fields.size()];
				return time ? std::optional(p.to_host_time(*time)) : std::nullopt;
			}
		};
	}

	template <typename Timestamp>
	std::vector<std::optional<Timestamp>> aggregate_timestamp<Timestamp>::collect_values() const {
		const auto& profiles = node_profiles(m_data);
		std::vector<std::optional<Timestamp>> result;
		result.reserve(profiles.size());
		std::transform(profiles.begin(), profiles.end(), std::back_inserter(result), projection());
		return result;
	}

	template <typename Timestamp>
	const std::vector<std::optional<Timestamp>>& aggregate_timestamp<Timestamp>::values() const& {
		static const std::vector<std::optional<Timestamp>> empty;
		if(!m_data) return empty;
		auto& cache = [&]() -> auto& {
			if constexpr(std::same_as<Timestamp, device_timestamp>) {
				return m_data->device[m_column];
			} else {
				return m_data->host[m_column];
			}
		}();
		std::call_once(cache.once, [&] { cache.values = collect_values(); });
		return cache.values;
	}

	template <typename Timestamp>
	size_t aggregate_timestamp<Timestamp>::num_readings() const {
		return count_present(node_profiles(m_data), projection());
	}

	namespace {
		void require_shared_clocks(const bool shared) {
			if(!shared) {
				throw std::logic_error("Timestamps of different nodes are only comparable with shared profiling clocks. "
				                       "Subtract two aggregate timestamps to compare the readings on each node.");
			}
		}
	} // namespace

	template <typename Timestamp>
	std::optional<Timestamp> aggregate_timestamp<Timestamp>::first() const {
		require_shared_clocks(is_shared());
		return extremum(node_profiles(m_data), std::less{}, projection());
	}

	template <typename Timestamp>
	std::optional<Timestamp> aggregate_timestamp<Timestamp>::last() const {
		require_shared_clocks(is_shared());
		return extremum(node_profiles(m_data), std::greater{}, projection());
	}

	template <typename Timestamp>
	aggregate_duration aggregate_timestamp<Timestamp>::operator-(const aggregate_timestamp& earlier) const {
		if(is_shared() != earlier.is_shared()) { throw std::invalid_argument("Cannot subtract profiling timestamps from different clock modes."); }
		const auto& ends = node_profiles(m_data);
		const auto& begins = node_profiles(earlier.m_data);
		if(ends.size() != begins.size()) { throw std::invalid_argument("Cannot subtract profiling timestamps with different node counts."); }

		// Shared timestamps of different submissions can stem from different calibrations, whereas a node's own clock keeps running.
		const bool use_node_clock = is_shared() && !is_converted() && !earlier.is_converted();
		const auto read_end = projection();
		const auto read_begin = earlier.projection();
		std::vector<std::optional<ns>> elapsed(ends.size());
		for(size_t i = 0; i < elapsed.size(); ++i) {
			const auto end = read_end(ends[i]);
			const auto begin = read_begin(begins[i]);
			if(!end || !begin) continue;
			elapsed[i] = use_node_clock
			                 ? detail::profiling_time_difference(on_node_clock(*end, *ends[i].calibration), on_node_clock(*begin, *begins[i].calibration))
			                 : detail::profiling_time_difference(end->time_since_epoch(), begin->time_since_epoch());
		}
		return aggregate_duration(std::move(elapsed));
	}

	template <typename Timestamp>
	aggregate_timestamp<host_timestamp> aggregate_timestamp<Timestamp>::to_host_time() const
	    requires std::same_as<Timestamp, device_timestamp>
	{
		if(!is_shared()) { throw std::logic_error("Device timestamps can only be placed on the host timeline with shared profiling clocks."); }
		aggregate_timestamp<host_timestamp> converted;
		converted.m_data = m_data;
		converted.m_column = host_fields.size() + m_column;
		return converted;
	}

	template class aggregate_timestamp<host_timestamp>;
	template class aggregate_timestamp<device_timestamp>;

	aggregated_event::aggregated_event(std::vector<event_profile> profiles) {
		if(profiles.empty()) { throw std::invalid_argument("An aggregated event requires at least one node profile."); }
		const bool shared = profiles.front().calibration.has_value();
		for(size_t i = 0; i < profiles.size(); ++i) {
			const auto& p = profiles[i];
			if(p.node_id != i || p.task_id != profiles.front().task_id || p.calibration.has_value() != shared) {
				throw std::invalid_argument("Expected profiles in node order for the same submission and clock mode.");
			}
		}

		m_data = std::make_shared<detail::aggregate_data>(std::move(profiles));
		const auto bind_columns = [&](const auto& columns) {
			for(size_t i = 0; i < columns.size(); ++i) {
				auto& column = this->*columns[i];
				column.m_data = m_data;
				column.m_column = i;
			}
		};
		bind_columns(host_members<aggregate_timestamp<host_timestamp>, aggregate_timestamp<device_timestamp>>());
		bind_columns(device_members<aggregate_timestamp<host_timestamp>, aggregate_timestamp<device_timestamp>>());
	}

	const std::vector<event_profile>& aggregated_event::profiles() const& { return node_profiles(m_data); }

	std::vector<aggregated_event> aggregate_events(const std::span<const local_event> events) {
		if(!detail::runtime::has_instance()) { throw std::logic_error("Cannot aggregate events without a Celerity runtime."); }
		std::vector<std::shared_ptr<detail::submission_profile>> profiles;
		profiles.reserve(events.size());
		for(const auto& event : events) {
			profiles.push_back(event.m_profile);
		}
		return detail::runtime::get_instance().aggregate_events(profiles);
	}

	aggregated_event aggregate_event(const local_event& event) { return std::move(aggregate_events(std::span(&event, 1)).front()); }

} // namespace experimental

namespace detail {

	using profile_span = std::span<const std::shared_ptr<submission_profile>>;

#if CELERITY_ENABLE_MPI
	namespace {

		// Use explicit fixed-width words, never the object representation of optional, chrono, or vector.
		// Task and node ids are already known from the collective. Each launch has twelve words, in launch index order.
		constexpr size_t words_per_kernel = 12;

		void pack_profile(std::vector<uint64_t>& words, const experimental::event_profile& profile) {
			static_assert(host_fields.size() + device_fields.size() <= 64);
			const auto length = words.size();
			words.push_back(0); // filled in after the last launch
			const auto mask = words.size();
			words.push_back(0);
			const auto pack_duration = [&](const ns t) { words.push_back(static_cast<uint64_t>(t.count())); };
			const auto pack_time = [&](const auto t) { pack_duration(t.time_since_epoch()); };
			size_t bit = 0;
			const auto pack_fields = [&](const auto& fields) {
				for(const auto field : fields) {
					if(const auto& value = profile.*field) {
						words[mask] |= uint64_t{1} << bit;
						pack_time(*value);
					}
					++bit;
				}
			};
			pack_fields(host_fields);
			pack_fields(device_fields);
			if(const auto& c = profile.calibration) {
				pack_duration(c->host_origin);
				pack_duration(c->age);
				pack_duration(c->host_uncertainty);
				pack_duration(c->device_uncertainty);
				words.push_back(c->device_origin);
			}
			for(const auto& k : profile.kernels) {
				words.push_back(k.device_id);
				pack_time(k.kernel_submit_begin);
				pack_time(k.kernel_submit_end);
				pack_time(k.complete);
				words.push_back(k.command_start.has_value() ? 1 : 0); // device timestamps are all present or all absent
				pack_time(k.command_submit.value_or(device_timestamp{}));
				pack_time(k.command_start.value_or(device_timestamp{}));
				pack_time(k.command_end.value_or(device_timestamp{}));
				pack_duration(k.device_clock_correction);
				words.push_back(k.raw_command_submit);
				words.push_back(k.raw_command_start);
				words.push_back(k.raw_command_end);
			}
			words[length] = words.size() - length - 1;
		}

		experimental::event_profile unpack_profile(
		    std::span<const uint64_t> words, const size_t nid, const size_t tid, const experimental::profiling_clock mode) {
			experimental::event_profile profile;
			profile.node_id = nid;
			profile.task_id = tid;
			const auto unpack = [&] {
				assert(!words.empty());
				const auto word = words.front();
				words = words.subspan(1);
				return word;
			};
			const auto unpack_duration = [&] { return ns(static_cast<ns::rep>(unpack())); };
			const auto unpack_host = [&] { return host_timestamp(unpack_duration()); };
			const auto unpack_device = [&] { return device_timestamp(unpack_duration()); };
			const auto mask = unpack();
			size_t bit = 0;
			for(const auto field : host_fields) {
				if((mask & (uint64_t{1} << bit++)) != 0) { profile.*field = unpack_host(); }
			}
			for(const auto field : device_fields) {
				if((mask & (uint64_t{1} << bit++)) != 0) { profile.*field = unpack_device(); }
			}
			if(mode == experimental::profiling_clock::shared) {
				profile.calibration = experimental::clock_calibration{unpack_duration(), unpack_duration(), unpack_duration(), unpack_duration(), unpack()};
			}
			assert(words.size() % words_per_kernel == 0);
			profile.kernels.reserve(words.size() / words_per_kernel);
			while(!words.empty()) {
				auto& k = profile.kernels.emplace_back();
				k.device_id = static_cast<size_t>(unpack());
				k.launch_index = profile.kernels.size() - 1;
				k.kernel_submit_begin = unpack_host();
				k.kernel_submit_end = unpack_host();
				k.complete = unpack_host();
				const bool has_device_times = unpack() != 0;
				const std::array device_times{unpack_device(), unpack_device(), unpack_device()};
				if(has_device_times) {
					k.command_submit = device_times[0];
					k.command_start = device_times[1];
					k.command_end = device_times[2];
				}
				k.device_clock_correction = unpack_duration();
				k.raw_command_submit = unpack();
				k.raw_command_start = unpack();
				k.raw_command_end = unpack();
			}
			return profile;
		}

		// Exchange a small, fixed number of words per node before the variable-length payload.
		template <size_t N>
		std::vector<uint64_t> gather_metadata(const MPI_Comm comm, const size_t num_nodes, const std::array<uint64_t, N>& local) {
			std::vector<uint64_t> received(N * num_nodes);
			// NOLINTNEXTLINE(mpi-type-mismatch) clang-tidy looks through the uint64_t typedef for vector::data().
			MPI_Allgather(local.data(), N, MPI_UINT64_T, received.data(), N, MPI_UINT64_T, comm);
			return received;
		}

		// An order-dependent digest lets all nodes compare their requests with a fixed number of words.
		uint64_t digest_submissions(const profile_span profiles) {
			uint64_t digest = 0xcbf29ce484222325u;
			for(const auto& profile : profiles) {
				digest = (digest ^ (profile ? profile->data.task_id : 0)) * 0x100000001b3u;
			}
			return digest;
		}

		// Each event is preceded by its length. The total is at least one word unless the batch is empty, so zero can report a failure.
		struct packed_batch {
			std::vector<uint64_t> words;
			std::exception_ptr error;

			uint64_t size() const { return error ? 0 : words.size(); }
		};

		packed_batch pack_batch(const profile_span profiles) {
			packed_batch batch;
			try {
				// Reserve for the length, presence mask, timestamps, calibration and one launch per event. More launches can grow the batch.
				batch.words.reserve(profiles.size() * (2 + host_fields.size() + device_fields.size() + 5 + words_per_kernel));
				for(const auto& profile : profiles) {
					pack_profile(batch.words, profile->get());
				}
			} catch(...) { batch.error = std::current_exception(); }
			return batch;
		}

		std::vector<experimental::aggregated_event> gather_profiles(
		    const MPI_Comm comm, const size_t num_nodes, const profile_span profiles, const experimental::profiling_clock mode, runtime& rt) {
			constexpr uint64_t invalid = 1;
			constexpr uint64_t pending = 2;
			uint64_t local_state = 0;
			for(const auto& profile : profiles) {
				if(!profile) {
					local_state |= invalid;
				} else if(!profile->is_ready()) {
					local_state |= pending;
				}
			}

			// A node whose submissions have completed announces its payload size right away, which saves a collective operation in the common case.
			packed_batch send;
			if(local_state == 0) { send = pack_batch(profiles); }

			// Validate on all nodes before waiting. A mismatched task might itself require communication from a node still holding it in lookahead.
			const auto digest = digest_submissions(profiles);
			const auto requests = gather_metadata(comm, num_nodes, std::array<uint64_t, 4>{profiles.size(), digest, local_state, send.size()});
			bool any_pending = false;
			std::vector<uint64_t> sizes(num_nodes);
			for(size_t i = 0; i < num_nodes; ++i) {
				if(requests[4 * i] != profiles.size() || requests[4 * i + 1] != digest || (requests[4 * i + 2] & invalid) != 0) {
					throw std::logic_error("All nodes must aggregate valid events for the same submissions in the same order.");
				}
				any_pending |= (requests[4 * i + 2] & pending) != 0;
				sizes[i] = requests[4 * i + 3];
			}
			if(profiles.empty()) return {};

			if(any_pending) {
				rt.flush_scheduler();
				for(const auto& profile : profiles) {
					profile->wait();
				}
				if(local_state != 0) { send = pack_batch(profiles); }
				sizes = gather_metadata(comm, num_nodes, std::array{send.size()});
			}

			// A zero size reports an extraction error to the other nodes, so none of them will wait in Allgatherv.
			std::vector<int> counts(num_nodes);
			std::vector<int> offsets(num_nodes);
			int total = 0;
			for(size_t i = 0; i < num_nodes; ++i) {
				if(sizes[i] == 0) {
					if(send.error) std::rethrow_exception(send.error);
					throw std::runtime_error("Failed to query profiling data on another node.");
				}
				if(sizes[i] > static_cast<uint64_t>(std::numeric_limits<int>::max() - total)) {
					throw std::length_error("Aggregated profiling data exceeds the MPI count limit.");
				}
				counts[i] = static_cast<int>(sizes[i]);
				offsets[i] = total;
				total += counts[i];
			}

			std::vector<uint64_t> received(total);
			MPI_Allgatherv(
			    send.words.data(), static_cast<int>(send.words.size()), MPI_UINT64_T, received.data(), counts.data(), offsets.data(), MPI_UINT64_T, comm);

			// Every node sent its events in the same order, so advance one cursor per node.
			std::vector<std::span<const uint64_t>> remaining(num_nodes);
			for(size_t i = 0; i < num_nodes; ++i) {
				remaining[i] = std::span(received).subspan(offsets[i], counts[i]);
			}
			std::vector<experimental::aggregated_event> events;
			events.reserve(profiles.size());
			for(const auto& profile : profiles) {
				std::vector<experimental::event_profile> node_profiles;
				node_profiles.reserve(num_nodes);
				for(size_t i = 0; i < num_nodes; ++i) {
					const auto length = remaining[i].front();
					node_profiles.push_back(unpack_profile(remaining[i].subspan(1, length), i, profile->data.task_id, mode));
					remaining[i] = remaining[i].subspan(1 + length);
				}
				events.emplace_back(std::move(node_profiles));
			}
			return events;
		}

	} // namespace
#endif

	std::vector<experimental::aggregated_event> profiling_session::aggregate(runtime& rt, const profile_span profiles) const {
#if CELERITY_ENABLE_MPI
		if(m_communicator) { return gather_profiles(m_communicator->get_native(), m_num_nodes, profiles, m_mode, rt); }
#endif
		if(std::any_of(profiles.begin(), profiles.end(), [](const auto& profile) { return profile == nullptr; })) {
			throw std::logic_error("Cannot aggregate an empty local_event.");
		}
		if(std::any_of(profiles.begin(), profiles.end(), [](const auto& profile) { return !profile->is_ready(); })) {
			rt.flush_scheduler();
			for(const auto& profile : profiles) {
				profile->wait();
			}
		}
		std::vector<experimental::aggregated_event> events;
		events.reserve(profiles.size());
		for(const auto& profile : profiles) {
			events.emplace_back(std::vector<experimental::event_profile>(1, profile->get()));
		}
		return events;
	}

} // namespace detail
} // namespace celerity
