#pragma once

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>


namespace celerity {
class queue;
namespace detail {
	struct aggregate_data;
	struct submission_profile;

	// A SYCL counter may cross the signed boundary even when the interval fits in a signed duration.
	constexpr std::chrono::nanoseconds profiling_time_difference(const std::chrono::nanoseconds end, const std::chrono::nanoseconds begin) noexcept {
		using ns = std::chrono::nanoseconds;
		return ns(static_cast<ns::rep>(static_cast<uint64_t>(end.count()) - static_cast<uint64_t>(begin.count())));
	}
} // namespace detail
} // namespace celerity

namespace celerity::experimental {

/// Selects how Celerity relates the timestamps of different nodes and devices to one another.
enum class profiling_clock {
	shared, ///< Estimate time since profiling started on node zero. Calibrate host and device clocks at runtime startup.
	local,  ///< Keep the readings of each node's steady clock and SYCL backend clock. No calibration is performed.
};

/// Enables profiling for all queues of the runtime. Each call to `queue::submit` then returns a valid `local_event`.
///
/// Call this on every node with the same `clock` before calling `runtime::init` or constructing the first buffer, queue or host object.
/// The runtime checks that all nodes agree at startup and throws `std::logic_error` on every node if they do not. An attempt to start
/// the runtime consumes the request, so call this function again before retrying. Once the runtime has started, repeating the call
/// with the same setting has no effect. Enabling profiling or changing the clock at that point throws `std::logic_error`.
///
/// Profiles contain what the system can measure. A device without `sycl::aspect::queue_profiling` reports no device timestamps, and a dry run
/// reports the scheduling of its single process but no execution.
void enable_profiling(profiling_clock clock = profiling_clock::shared);

/// Tags readings of the host's steady clock. This is only a tag for `std::chrono::time_point` and cannot be read like a clock.
struct host_timeline {
	using duration = std::chrono::nanoseconds;
	using rep = duration::rep;
	using period = duration::period;
	using time_point = std::chrono::time_point<host_timeline>;
	static constexpr bool is_steady = true;
};

/// Tags readings of the clock behind SYCL event profiling information. Like `host_timeline`, this is only a tag.
struct device_timeline {
	using duration = std::chrono::nanoseconds;
	using rep = duration::rep;
	using period = duration::period;
	using time_point = std::chrono::time_point<device_timeline>;
	static constexpr bool is_steady = true;
};

/// With shared clocks, an estimate of the time since profiling started on node zero. With local clocks, a reading of the node's steady clock.
using host_timestamp = host_timeline::time_point;

/// With shared clocks, an estimate of the time since profiling started on node zero. With local clocks, a timestamp as reported by SYCL.
/// A distinct type, because the two clocks are unrelated with local clocks and related only through a calibration with shared clocks.
/// Subtracting or comparing a host and a device timestamp therefore does not compile. See `event_profile::to_host_time`.
using device_timestamp = device_timeline::time_point;

/// Returns the interval between two device timestamps. Subtracts the underlying 64-bit counters before interpreting the result
/// as a signed duration, so that intervals shorter than 2^63 nanoseconds are preserved across the signed boundary. When a local
/// SYCL counter crosses this boundary, use the sign of the difference to order the readings. Relational operators compare the
/// signed values stored in the time points.
constexpr std::chrono::nanoseconds operator-(const device_timestamp end, const device_timestamp begin) noexcept {
	return detail::profiling_time_difference(end.time_since_epoch(), begin.time_since_epoch());
}

/// The calibration in effect at submission. The uncertainties describe the sampling intervals at calibration time.
/// Neither estimate accounts for subsequent clock drift.
struct clock_calibration {
	std::chrono::nanoseconds host_origin;        ///< Add to a shared host timestamp's `time_since_epoch()` to recover the local steady-clock reading.
	std::chrono::nanoseconds age;                ///< Time between completing this calibration and entering `queue::submit`.
	std::chrono::nanoseconds host_uncertainty;   ///< Half the shortest round trip to node zero, or zero on node zero.
	std::chrono::nanoseconds device_uncertainty; ///< Adds half the shortest SYCL submission interval to `host_uncertainty` if any device supports profiling.
	uint64_t device_origin = 0;                  ///< Estimated SYCL counter at shared time zero, modulo 2^64. Zero if no device reports timestamps.
};

/// Milestones of one submission, shared by `event_profile` and `aggregated_event`. A stage can be absent on some or all nodes.
///
/// For stages with multiple operations, the window on each node spans the first start and the last end. It can include gaps
/// and overlap other stages. Copies and network transfers are attributed to the submission that needs the data, including
/// transfers on nodes that execute no kernel or host task for this submission.
template <typename HostTimestamp, typename DeviceTimestamp>
struct event_timestamps {
	HostTimestamp submit;                  ///< Entry into `queue::submit`, before invoking the command group function.
	HostTimestamp task_build_begin;        ///< The application thread starts creating the task from the command group.
	HostTimestamp task_build_end;          ///< Dependency analysis is complete and the task is ready for the scheduler.
	HostTimestamp command_build_begin;     ///< The scheduler starts generating commands for this task.
	HostTimestamp command_build_end;       ///< All local commands have been generated, possibly none.
	HostTimestamp instruction_build_begin; ///< The scheduler starts compiling the first local command, possibly after some delay due to lookahead.
	HostTimestamp instruction_build_end;   ///< The scheduler has compiled the last local command into instructions.
	HostTimestamp copy_begin;              ///< The executor issues the first local copy, including staging copies.
	HostTimestamp copy_end;                ///< The executor observes completion of the last local copy.
	HostTimestamp network_begin;           ///< The executor issues the first payload send or receive. Excludes control messages.
	HostTimestamp network_end;             ///< The executor observes completion of the last send or receive, including split receives and gathers.
	HostTimestamp transfer_begin;          ///< Earliest of `copy_begin` and `network_begin`, if either occurred.
	HostTimestamp transfer_end;            ///< Latest of `copy_end` and `network_end`, if either occurred.
	HostTimestamp kernel_submit_begin;     ///< The submission thread enters the first call to `sycl::queue::submit` for a kernel.
	HostTimestamp kernel_submit_end;       ///< The last such call returns.
	DeviceTimestamp command_submit;        ///< Earliest SYCL command submission among kernels with device timestamps.
	DeviceTimestamp command_start;         ///< Earliest start of kernel execution on a device with timestamps.
	DeviceTimestamp command_end;           ///< Latest end of kernel execution on a device with timestamps.
	HostTimestamp host_task_start;         ///< A host worker thread starts executing the first host task.
	HostTimestamp host_task_end;           ///< A host worker thread finishes executing the last host task.
	HostTimestamp complete;                ///< The executor has received the final batch and retired all local instructions for this submission.
};

/// One local device launch. The host observes that the launch executes between `kernel_submit_begin` and `complete`.
///
/// The command timestamps are those of the SYCL event. They are empty, and the raw values zero, if the device lacks `sycl::aspect::queue_profiling`.
/// The raw values preserve the unmodified SYCL timestamps even when using a shared clock.
///
/// A device clock can drift against the host clock after calibration. With shared clocks, the command timestamps are therefore adjusted where
/// they contradict the host's observations. `command_submit` is confined to the submission interval, and `command_start` and `command_end` are
/// moved together by `device_clock_correction`, so that the launch neither starts before `command_submit` nor ends after `complete`. Their
/// difference is never changed. If the launch cannot satisfy both limits, it keeps the first. An interval between distinct launches
/// includes the difference of their corrections. With local clocks nothing is adjusted.
struct kernel_profile {
	size_t device_id;                                 ///< Index of the device among those selected on this node.
	size_t launch_index;                              ///< Zero-based index in this node's `event_profile::kernels`, in instruction generation order.
	host_timestamp kernel_submit_begin;               ///< The submission thread is about to submit the kernel to SYCL.
	host_timestamp kernel_submit_end;                 ///< The SYCL submission returned.
	host_timestamp complete;                          ///< The executor observed that the launch has completed.
	std::optional<device_timestamp> command_submit;   ///< Submission of this command as reported by SYCL, subject to the bounds above.
	std::optional<device_timestamp> command_start;    ///< Start of execution on the device.
	std::optional<device_timestamp> command_end;      ///< End of execution on the device.
	std::chrono::nanoseconds device_clock_correction; ///< Zero if the device timestamps were consistent with the host's observations.
	uint64_t raw_command_submit;                      ///< Unmodified SYCL `command_submit` counter in nanoseconds.
	uint64_t raw_command_start;                       ///< Unmodified SYCL `command_start` counter in nanoseconds.
	uint64_t raw_command_end;                         ///< Unmodified SYCL `command_end` counter in nanoseconds.
};

/// Completed measurements on one node. Stages that did not occur or could not be measured on this node have empty timestamps.
struct event_profile : event_timestamps<std::optional<host_timestamp>, std::optional<device_timestamp>> {
	size_t node_id = 0;                           ///< Celerity node on which these measurements were taken.
	size_t task_id = 0;                           ///< Task generated by this submission. The id is the same on all nodes.
	std::optional<clock_calibration> calibration; ///< Present only in shared clock mode.
	std::vector<kernel_profile> kernels;          ///< In instruction generation order, independent of completion order.

	/// Places a device timestamp from this profile on the host timeline to compare it with host timestamps. Throws `std::logic_error`
	/// with local clocks. The result is an estimate. See `clock_calibration` for the uncertainty at calibration time and
	/// `kernel_profile` for the bounds applied to individual launches.
	host_timestamp to_host_time(device_timestamp time) const;
};

/// An interval on each participating node, typically obtained by subtracting two `aggregate_timestamp`s.
/// All statistics skip nodes without a value and return `std::nullopt` if no node has one.
class aggregate_duration {
  public:
	using duration = std::chrono::nanoseconds;
	using average_duration = std::chrono::duration<double, std::nano>;

	/// Constructs an empty set of intervals.
	aggregate_duration() = default;

	/// Constructs a set of intervals from one entry per node in node order.
	explicit aggregate_duration(std::vector<std::optional<duration>> values) : m_values(std::move(values)) {}

	/// Indexed by node id, including empty entries for nodes on which one of the stages did not occur.
	/// A named duration owns the returned vector. Calling `values()` on a temporary returns the vector by value.
	const std::vector<std::optional<duration>>& values() const& { return m_values; }
	std::vector<std::optional<duration>> values() && { return std::move(m_values); }
	std::vector<std::optional<duration>> values() const&& { return m_values; }

	/// The number of nodes that have a value.
	size_t num_readings() const;

	std::optional<duration> min() const;            ///< Shortest interval on any node.
	std::optional<duration> max() const;            ///< Longest interval on any node.
	std::optional<average_duration> mean() const;   ///< Arithmetic mean in floating-point nanoseconds.
	std::optional<average_duration> median() const; ///< Median in floating-point nanoseconds, averaging the two middle readings for an even count.

  private:
	std::vector<std::optional<duration>> m_values;
};

/// The timestamp of one stage on each participating node. Instantiated for `host_timestamp` and `device_timestamp`.
///
/// A copy can outlive the `aggregated_event` from which it was obtained. It keeps all node profiles of that submission alive,
/// including the individual kernel launches. To keep just the readings of this stage, copy the vector returned by `values()`.
template <typename Timestamp>
class aggregate_timestamp {
  public:
	/// Indexed by node id, including empty entries for nodes on which this stage did not occur.
	/// With shared clocks, all readings are on the common timeline. With local clocks every node reports its own clock,
	/// so readings of different nodes are unrelated. Subtract two aggregates to compare readings node by node.
	///
	/// The first call on a named timestamp caches the vector in the aggregate. Calling `values()` on a temporary returns
	/// an owning vector instead.
	const std::vector<std::optional<Timestamp>>& values() const&;
	std::vector<std::optional<Timestamp>> values() const&& { return collect_values(); }

	/// The number of nodes on which this stage occurred.
	size_t num_readings() const;

	/// The earliest reading on any node, or `std::nullopt` if no node has one. Throws `std::logic_error` with local clocks.
	std::optional<Timestamp> first() const;

	/// The latest reading on any node, or `std::nullopt` if no node has one. Throws `std::logic_error` with local clocks.
	std::optional<Timestamp> last() const;

	/// Time elapsed since `earlier` on each node where both stages occurred. The operands can belong to different submissions.
	/// Subtraction preserves per-launch corrections. For readings of one clock it removes changes of calibration between
	/// submissions. If either operand was obtained with `to_host_time()`, the interval uses the shared timeline instead.
	/// See `kernel_profile::raw_command_start` and related fields for the original SYCL readings.
	/// Throws `std::invalid_argument` if the clock modes or node counts do not match.
	aggregate_duration operator-(const aggregate_timestamp& earlier) const;

	/// Places device timestamps on the host timeline to compare them with host timestamps. See `event_profile::to_host_time` for the accuracy.
	/// Throws `std::logic_error` with local clocks.
	aggregate_timestamp<host_timestamp> to_host_time() const
	    requires std::same_as<Timestamp, device_timestamp>;

  private:
	friend struct aggregated_event;
	template <typename>
	friend class aggregate_timestamp;

	bool is_shared() const;
	bool is_converted() const;
	auto projection() const;
	std::vector<std::optional<Timestamp>> collect_values() const;

	// Each timestamp can outlive its aggregate. All columns of one aggregate share the original node profiles.
	std::shared_ptr<const detail::aggregate_data> m_data;
	size_t m_column = 0;
};

/// Measurements from one submission on all nodes. Each member inherited from `event_timestamps` is an `aggregate_timestamp`.
struct aggregated_event : event_timestamps<aggregate_timestamp<host_timestamp>, aggregate_timestamp<device_timestamp>> {
	/// Constructs an aggregate from completed profiles without communicating with other nodes. Throws `std::invalid_argument`
	/// if `profiles` is empty, the node ids are not consecutive starting at zero, or the task ids or clock modes differ.
	explicit aggregated_event(std::vector<event_profile> profiles);

	/// Original profiles in node order, including each individual kernel launch and calibration.
	/// Returns a reference on a named aggregate and an owning vector on a temporary.
	const std::vector<event_profile>& profiles() const&;
	std::vector<event_profile> profiles() const&& { return profiles(); }

  private:
	std::shared_ptr<const detail::aggregate_data> m_data;
};

/// A copyable handle to a single submission on this node. Destruction never waits for the submission.
///
/// Copies share the result, which remains available after destruction of the queue. The first query after local completion
/// reads the SYCL events. Concurrent readers share these readings and each receives a copy of the profile. If a native
/// query fails, subsequent queries rethrow the same exception.
class local_event {
  public:
	/// Constructs an empty event, as returned by `queue::submit` when profiling is disabled.
	local_event() = default;

	/// True for a submission to a runtime with profiling enabled.
	bool valid() const { return m_profile != nullptr; }

	/// Returns the completed profile, or `std::nullopt` while local work is pending. Throws `std::logic_error` for an invalid event.
	/// This never flushes the scheduler, so polling alone need not make progress if lookahead is holding back commands.
	[[nodiscard]] std::optional<event_profile> try_get_profiling_info() const;

	/// Waits until this node has completed its part of the submission and returns its profile. Throws `std::logic_error` for an invalid event.
	///
	/// This is a local operation and inserts no synchronization into the queue. While work is pending, call it on the application thread
	/// because it flushes this node's scheduler lookahead. On a node without local commands, completion still follows the scheduling of
	/// earlier commands. If work depends on another node, that node must also make progress. Call this function on every node for the
	/// same submission, flush on every node before waiting on a subset of nodes, or use `aggregate_event` collectively.
	[[nodiscard]] event_profile get_profiling_info() const;

  private:
	friend class celerity::queue;
	friend std::vector<aggregated_event> aggregate_events(std::span<const local_event> events);
	explicit local_event(std::shared_ptr<detail::submission_profile> profile) : m_profile(std::move(profile)) {}

	std::shared_ptr<detail::submission_profile> m_profile;
};

/// Collectively obtains a completed profile on all nodes. Call on the application thread for the same submission on every node.
/// This can flush scheduler lookahead and waits for the selected submission without inserting a queue-wide synchronization.
/// Equivalent to aggregating a single submission with `aggregate_events` and returning the first result.
[[nodiscard]] aggregated_event aggregate_event(const local_event& event);

/// Collectively obtains completed profiles for several submissions, in input order, on each node. Batching uses the same
/// number of MPI collectives as a single submission. The payload grows with the number of profiles and kernel launches.
///
/// Call on the application thread of a running, profiled runtime with the same submissions in the same order on every node.
/// All nodes participate even for an empty batch, which returns an empty vector. If any submission is pending, all nodes
/// flush their scheduler lookahead and wait for their part of the requested submissions.
///
/// Throws `std::logic_error` if profiling is unavailable, an event is invalid or a mismatch is detected between nodes.
/// A failed native query propagates its exception on the affected node and causes `std::runtime_error` on the others.
/// Throws `std::length_error` if the combined payload exceeds the MPI count limit.
[[nodiscard]] std::vector<aggregated_event> aggregate_events(std::span<const local_event> events);

/// Convenience overload for a list of events, e.g. `aggregate_events({first, last})`.
[[nodiscard]] inline std::vector<aggregated_event> aggregate_events(const std::initializer_list<local_event> events) {
	return aggregate_events(std::span(events.begin(), events.size()));
}

/// Collectively resamples the shared clocks for all queues. Call on the application thread on every node.
/// Existing submissions retain their original calibration. If sampling the device clocks throws on any node, all nodes keep
/// the previous calibration. The affected nodes rethrow the exception and the others throw `std::runtime_error`.
/// Throws `std::logic_error` if profiling is disabled or uses local clocks.
void recalibrate_profiling_clocks(queue& q);

} // namespace celerity::experimental
