#pragma once

#include "async_event.h"
#include "profiling.h"
#include "types.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>


namespace celerity::detail {

/// The local steady clock and the SYCL backend clock have unrelated epochs. Keep the SYCL origin in its unsigned counter domain.
struct profiling_clock_mapping {
	using ns = std::chrono::nanoseconds;
	using clock = std::chrono::steady_clock;

	std::optional<experimental::clock_calibration> calibration;
	clock::time_point sampled_at;

	experimental::host_timestamp from_host(const clock::time_point time) const {
		return experimental::host_timestamp(std::chrono::duration_cast<ns>(time.time_since_epoch()) - (calibration ? calibration->host_origin : ns::zero()));
	}

	experimental::host_timestamp now() const { return from_host(clock::now()); }

	experimental::device_timestamp from_device(const uint64_t time) const {
		// Subtract in the unsigned domain before converting the (possibly negative) interval.
		return experimental::device_timestamp(ns(static_cast<ns::rep>(time - (calibration ? calibration->device_origin : 0))));
	}
};

/// This state travels with scheduler events and instruction batches, independently of the lifetime of all three graphs.
/// Each stage writes its own fields. Only the executor publishes the result, once it has seen the final batch and retired all work.
struct submission_profile {
	using ns = std::chrono::nanoseconds;
	using clock = std::chrono::steady_clock;

	explicit submission_profile(const profiling_clock_mapping& mapping, node_id nid, clock::time_point submitted_at);

	const profiling_clock_mapping mapping;
	experimental::event_profile data;

	// Executor thread only. Batches can finish executing while the scheduler is still compiling commands for the same submission.
	struct kernel_execution {
		device_id device;
		async_event event;
		/// When the executor retired the launch. The initializer allows aggregate initialization without this member.
		clock::time_point completed{}; // NOLINT(readability-redundant-member-init)
	};

	std::vector<kernel_execution> kernels;
	size_t pending_instructions = 0;
	bool all_batches_received = false;

	void record_copy_begin();
	void record_copy_end();
	void record_network_begin();
	void record_network_end();
	void record_host_task(const host_time_interval& interval);
	void complete_if_ready();

	bool is_ready() const { return m_ready.load(std::memory_order_acquire); }
	void wait() const { m_ready.wait(false, std::memory_order_acquire); }

	/// May be called only after observing completion. Native queries are performed by the reader and cached across event copies.
	const experimental::event_profile& get();

  private:
	std::atomic<bool> m_ready = false;
	std::once_flag m_query;
	std::exception_ptr m_error;
};

struct instruction_batch;
struct batch_profile;

/// Executor-local ownership of in-flight measurements. No profile references are retained in the graphs.
class instruction_profiler {
  public:
	void track(const instruction_batch& batch, const batch_profile& origin);
	bool empty() const { return m_pending.empty(); }
	void issue(instruction_id iid);
	void retire(instruction_id iid, async_event* event = nullptr);

  private:
	enum class operation { other, kernel, host_task, copy, network, split_receive, await_receive };
	struct entry {
		std::shared_ptr<submission_profile> profile;
		operation op = operation::other;
		size_t launch_index = 0;
	};
	std::unordered_map<instruction_id, entry> m_pending;
};

} // namespace celerity::detail
