#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <celerity.h>

#if CELERITY_ENABLE_MPI
#include <mpi.h>
#endif


namespace cx = celerity::experimental;

namespace {
bool reject_empty_device_list(int& argc, char**& argv) {
	// An empty device list fails device selection on every rank after MPI has been initialized.
	try {
		celerity::runtime::init(&argc, &argv, std::vector<sycl::device>{});
		return false;
	} catch(const std::runtime_error& e) { return std::string_view(e.what()).find("Device selection failed") != std::string_view::npos; }
}

bool reject_profiling_mismatch(int& argc, char**& argv) {
	// All ranks must reject conflicting profiling requests before any of them starts clock calibration.
	if(std::string_view(argv[2]) == "on") { cx::enable_profiling(); }
	try {
		celerity::runtime::init(&argc, &argv);
		return false;
	} catch(const std::logic_error& e) { return std::string_view(e.what()).find("enable_profiling") != std::string_view::npos; }
}
} // namespace

// The regular test fixture manages the MPI session and permits restarts across tests. Use a fresh process to exercise the application lifetime rules.
int main(int argc, char** argv) {
	if(argc != 2 && argc != 3) return EXIT_FAILURE;
	const std::string_view mode = argv[1];
	const bool mismatch = argc == 3;
	const bool rejected = mismatch ? reject_profiling_mismatch(argc, argv) : reject_empty_device_list(argc, argv);
	if(!rejected) return EXIT_FAILURE;

#if CELERITY_ENABLE_MPI
	// The same MPI session must still be available for a retry.
	int initialized = 0;
	int finalized = 0;
	MPI_Initialized(&initialized);
	MPI_Finalized(&finalized);
	if(initialized == 0 || finalized != 0) return EXIT_FAILURE;
#endif

	if(mode == "exit") return EXIT_SUCCESS; // Open MPI detects processes exiting without finalization.
	if(mode == "retry") {
		if(mismatch) { cx::enable_profiling(cx::profiling_clock::local); }
		celerity::queue q;
		const auto event = q.submit([](celerity::handler& cgh) { cgh.host_task(celerity::on_master_node, [] {}); });
		if(mismatch && !event.get_profiling_info().complete) return EXIT_FAILURE;
		q.wait();
	}

	celerity::runtime::shutdown();
#if CELERITY_ENABLE_MPI
	MPI_Finalized(&finalized);
	if(finalized == 0) return EXIT_FAILURE;
#endif

	try {
		celerity::queue q;
		return EXIT_FAILURE;
	} catch(const std::logic_error&) { return EXIT_SUCCESS; }
}
