#pragma once

#include "profiling.h"
#include "submission_profile.h"
#include "types.h"
#include "version.h"

#include <chrono>
#include <memory>
#include <span>
#include <vector>

#include <sycl/sycl.hpp>

#if CELERITY_ENABLE_MPI
#include "mpi_communicator.h"
#endif


namespace celerity::detail {

class runtime;

/// Application-thread state, created only for profiling. The communicator is disjoint from executor traffic and user collectives.
class profiling_session {
  public:
	profiling_session(experimental::profiling_clock mode, node_id local_nid, size_t num_nodes, const std::vector<sycl::device>& devices);
	profiling_session(const profiling_session&) = delete;
	profiling_session(profiling_session&&) = delete;
	profiling_session& operator=(const profiling_session&) = delete;
	profiling_session& operator=(profiling_session&&) = delete;
	~profiling_session() = default;

	experimental::profiling_clock get_mode() const { return m_mode; }

	/// Snapshots the current mapping before invoking the command group function. A later calibration must not affect a pending submission.
	std::shared_ptr<submission_profile> begin_submission() const;

	/// Collectively validates the requested submissions before waiting for them. Even a node with no local work may have to flush
	/// scheduler lookahead to allow its peers to complete.
	std::vector<experimental::aggregated_event> aggregate(runtime& rt, std::span<const std::shared_ptr<submission_profile>> profiles) const;

	/// Replaces the shared clock mapping for future submissions only if sampling succeeded on every node.
	void recalibrate(const std::vector<sycl::device>& devices);

  private:
	using ns = std::chrono::nanoseconds;
	int collective_flags(int flags) const;
	const experimental::profiling_clock m_mode;
	const node_id m_local_nid;
	const size_t m_num_nodes;
	const ns m_reference_start;
	profiling_clock_mapping m_mapping;
#if CELERITY_ENABLE_MPI
	std::unique_ptr<mpi_communicator> m_communicator;
#endif
};

} // namespace celerity::detail
