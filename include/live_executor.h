#pragma once

#include "double_buffered_queue.h"
#include "executor.h"
#include "types.h"

#include <chrono>
#include <memory>
#include <optional>
#include <thread>
#include <variant>
#include <vector>


namespace celerity::detail::live_executor_detail {

struct user_allocation_transfer {
	allocation_id aid;
	void* ptr = nullptr;
};
struct host_object_transfer {
	host_object_id hoid = 0;
	std::unique_ptr<host_object_instance> instance;
};
struct reducer_transfer {
	reduction_id rid = 0;
	std::unique_ptr<reducer> reduction;
};
struct scheduler_idle_state_change {
	bool is_idle = false;
};
/// Kept behind a pointer so that profiling does not enlarge `submission`.
struct profiled_instruction_batch {
	instruction_batch batch;
	batch_profile profile;
};
using submission = std::variant<instruction_batch, std::unique_ptr<profiled_instruction_batch>, user_allocation_transfer, host_object_transfer,
    reducer_transfer, scheduler_idle_state_change>;

// The scheduler pushes one submission per compiled command while the executor polls the same queue. Even an empty shared_ptr in each batch
// would increase the amount of data moved between these threads and reduce throughput for short kernels.
static_assert(sizeof(submission) == sizeof(std::variant<instruction_batch>), "executor submissions must not grow beyond a plain instruction batch");

} // namespace celerity::detail::live_executor_detail

namespace celerity::detail {

class communicator;
class backend;

/// Executor implementation for a normal (non-dry) run of a Celerity application. Internal instruction dependencies are resolved by means of an
/// out_of_order_engine and receive_arbiter, and the resulting operations dispatched to a `backend` and `communicator` implementation.
class live_executor final : public executor {
  public:
	struct policy_set {
		std::optional<std::chrono::milliseconds> progress_warning_timeout = std::chrono::seconds(20);
	};

	/// Operations are dispatched to `backend` and `root_comm` or one of its clones.
	/// `dlg` (optional) receives notifications about reached horizons and epochs from the executor thread.
	explicit live_executor(
	    std::unique_ptr<backend> backend, std::unique_ptr<communicator> root_comm, executor::delegate* dlg, const policy_set& policy = default_policy_set());

	live_executor(const live_executor&) = delete;
	live_executor(live_executor&&) = delete;
	live_executor& operator=(const live_executor&) = delete;
	live_executor& operator=(live_executor&&) = delete;

	~live_executor() override;

	void track_user_allocation(allocation_id aid, void* ptr) override;
	void track_host_object_instance(host_object_id hoid, std::unique_ptr<host_object_instance> instance) override;
	void track_reducer(reduction_id rid, std::unique_ptr<reducer> reducer) override;

	void submit(instruction_batch batch, batch_profile profile) override;

	void notify_scheduler_idle(const bool is_idle) override;

	std::chrono::nanoseconds get_starvation_time() const override;

	std::chrono::nanoseconds get_active_time() const override;

  private:
	friend struct executor_testspy;

	struct impl;

	std::unique_ptr<communicator> m_root_comm; // created and destroyed outside of executor thread
	double_buffered_queue<live_executor_detail::submission> m_submission_queue;
	std::unique_ptr<impl> m_impl;
	std::thread m_thread;

	void thread_main();

	/// Default-constructs a `policy_set` - this must be a function because we can't use the implicit default constructor of `policy_set`, which has member
	/// initializers, within its surrounding class (Clang diagnostic).
	constexpr static policy_set default_policy_set() { return {}; }
};

} // namespace celerity::detail
