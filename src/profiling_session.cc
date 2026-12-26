#include "profiling_session.h"

#include "log.h"
#include "profiling.h"
#include "submission_profile.h"
#include "version.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

#if CELERITY_ENABLE_MPI
#include <mpi.h>
#endif


namespace celerity::detail {

namespace {

	using ns = std::chrono::nanoseconds;
	using clock = std::chrono::steady_clock;

	constexpr int num_clock_samples = 8;

	ns host_now() { return std::chrono::duration_cast<ns>(clock::now().time_since_epoch()); }

	// The SYCL specification puts command_submit inside the host call to submit. In practice it can precede the end of the command group function.
	// It also guarantees that all devices of a backend share a timebase, and all selected devices on a node share a backend. Use the tightest bracket
	// across devices to preserve native differences. Devices that cannot profile their queues do not report device timestamps and need no mapping.
	//
	// The sample describes a temporary queue at this moment. An implementation whose start and end timestamps drift against its submit timestamps
	// (AdaptiveCpp derives them from a per-queue reference and the time the device reports to have elapsed since) is not captured by any sample.
	// Each launch therefore reconciles its timestamps with what the host observed, see reconcile_with_host().
	void sample_devices(const std::vector<sycl::device>& devices, profiling_clock_mapping& mapping) {
		ns shortest = ns::max();
		for(const auto& device : devices) {
			if(!device.has(sycl::aspect::queue_profiling)) continue;
			sycl::queue q(device, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
			const auto marker = [&] { return q.submit([](sycl::handler& cgh) { cgh.single_task([] {}); }); };
			marker().wait_and_throw(); // exclude first-launch overhead
			for(int i = 0; i < num_clock_samples; ++i) {
				const auto before = clock::now();
				auto event = marker();
				const auto after = clock::now();
				event.wait_and_throw();
				const auto width = std::chrono::duration_cast<ns>(after - before);
				if(width < shortest) {
					shortest = width;
					const auto native = event.get_profiling_info<sycl::info::event_profiling::command_submit>();
					const auto shared = mapping.from_host(before).time_since_epoch() + width / 2;
					mapping.calibration->device_origin = native - static_cast<uint64_t>(shared.count());
				}
			}
		}
		mapping.calibration->device_uncertainty = mapping.calibration->host_uncertainty + (shortest == ns::max() ? ns::zero() : (shortest + ns{1}) / 2);
	}

#if CELERITY_ENABLE_MPI
	// A reading on node zero lies between the peer's send and receive. The shortest round trip gives the narrowest interval for its offset.
	void sample_hosts(const MPI_Comm comm, const node_id local_nid, const size_t num_nodes, experimental::clock_calibration& calibration) {
		constexpr int tag = 0;
		ns shortest = ns::max();
		for(int peer = 1; peer < static_cast<int>(num_nodes); ++peer) {
			if(local_nid != 0 && local_nid != static_cast<size_t>(peer)) continue;
			for(int i = 0; i < num_clock_samples; ++i) {
				int64_t reference = 0;
				if(local_nid == 0) {
					MPI_Recv(nullptr, 0, MPI_BYTE, peer, tag, comm, MPI_STATUS_IGNORE);
					reference = (host_now() - calibration.host_origin).count();
					MPI_Send(&reference, 1, MPI_INT64_T, peer, tag, comm);
				} else {
					const auto before = host_now();
					MPI_Send(nullptr, 0, MPI_BYTE, 0, tag, comm);
					MPI_Recv(&reference, 1, MPI_INT64_T, 0, tag, comm, MPI_STATUS_IGNORE);
					const auto after = host_now();
					if(after - before < shortest) {
						shortest = after - before;
						calibration.host_origin = before + shortest / 2 - ns{reference};
						calibration.host_uncertainty = (shortest + ns{1}) / 2;
					}
				}
			}
		}
	}
#endif

} // namespace

profiling_session::profiling_session(
    const experimental::profiling_clock mode, const node_id local_nid, const size_t num_nodes, const std::vector<sycl::device>& devices)
    : m_mode(mode), m_local_nid(local_nid), m_num_nodes(num_nodes), m_reference_start(host_now()) {
#if CELERITY_ENABLE_MPI
	if(num_nodes > 1) { m_communicator = std::make_unique<mpi_communicator>(collective_clone_from, MPI_COMM_WORLD); }
#endif
	for(size_t did = 0; did < devices.size(); ++did) {
		if(!devices[did].has(sycl::aspect::queue_profiling)) {
			CELERITY_WARN("Device D{} does not support sycl::aspect::queue_profiling. Profiles will not contain device timestamps for its kernels.", did);
		}
	}
	// The runtime has verified that all nodes selected the same clock, so they all take part in the collective calibration.
	if(mode == experimental::profiling_clock::shared) { recalibrate(devices); }
}

int profiling_session::collective_flags(int flags) const {
#if CELERITY_ENABLE_MPI
	if(m_communicator) { MPI_Allreduce(MPI_IN_PLACE, &flags, 1, MPI_INT, MPI_BOR, m_communicator->get_native()); }
#endif
	return flags;
}

std::shared_ptr<submission_profile> profiling_session::begin_submission() const {
	return std::make_shared<submission_profile>(m_mapping, m_local_nid, clock::now());
}

void profiling_session::recalibrate(const std::vector<sycl::device>& devices) {
	if(m_mode != experimental::profiling_clock::shared) { throw std::logic_error("Recalibration requires shared profiling clocks."); }

	profiling_clock_mapping mapping;
	mapping.calibration.emplace();
	mapping.calibration->host_origin = m_reference_start;
#if CELERITY_ENABLE_MPI
	if(m_communicator) { sample_hosts(m_communicator->get_native(), m_local_nid, m_num_nodes, *mapping.calibration); }
#endif
	std::exception_ptr error;
	try {
		sample_devices(devices, mapping);
	} catch(...) { error = std::current_exception(); }

	// Keep the previous mapping on all nodes if any one of them failed.
	if(collective_flags(error ? 1 : 0) != 0) {
		if(error) std::rethrow_exception(error);
		throw std::runtime_error("Device clock calibration failed on another node.");
	}
	mapping.sampled_at = clock::now();
	m_mapping = mapping;
}

} // namespace celerity::detail
