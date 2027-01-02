#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <celerity.h>

#if CELERITY_ENABLE_MPI
#include <mpi.h>

#include "testspy/runtime_testspy.h"
#endif


namespace {
#if CELERITY_ENABLE_MPI
// Register before MPI initialization so this runs after Celerity's exit handler, even without an MPI launcher.
void require_mpi_finalized() {
	int finalized = 0;
	if(MPI_Finalized(&finalized) != MPI_SUCCESS || finalized == 0) std::_Exit(EXIT_FAILURE);
}

bool reject_partial_initialization(int& argc, char**& argv) {
	int rank = -1;
	int size = 0;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	if(size < 2) return false;

	// Simulate a failure on just one node. Everyone must be able to retry instead of entering mismatched collectives.
	try {
		celerity::runtime::init(&argc, &argv, [rank](const sycl::device&) {
			if(rank == 1) throw std::runtime_error("test selector failed");
			return 1;
		});
		return false;
	} catch(const std::runtime_error& e) {
		if(std::string_view(e.what()) != (rank == 1 ? "test selector failed" : "Device initialization failed on another node")) return false;
	}

	// A second attempt gets past selection on every rank. An agreement before
	// backend construction would leave the other ranks waiting in MPI_Comm_dup.
	try {
		if(rank == 1) {
			celerity::detail::runtime_testspy::fail_backend_initialization(&argc, &argv);
		} else {
			celerity::runtime::init(&argc, &argv);
		}
		return false;
	} catch(const std::runtime_error& e) {
		return std::string_view(e.what()) == (rank == 1 ? "test backend failed" : "Device initialization failed on another node");
	}
}
#endif

bool reject_empty_device_list(int& argc, char**& argv) {
	// An empty device list fails device selection on every rank after MPI has been initialized.
	try {
		celerity::runtime::init(&argc, &argv, std::vector<sycl::device>{});
		return false;
	} catch(const std::runtime_error& e) { return std::string_view(e.what()).find("Device selection failed") != std::string_view::npos; }
}
} // namespace

// The regular test fixture manages the MPI session and permits restarts across tests. Use a fresh process to exercise the application lifetime rules.
int main(int argc, char** argv) {
	if(argc != 2) return EXIT_FAILURE;
	const std::string_view mode = argv[1];
#if CELERITY_ENABLE_MPI
	if(std::atexit(require_mpi_finalized) != 0) return EXIT_FAILURE;
#endif
	if(!reject_empty_device_list(argc, argv)) return EXIT_FAILURE;

#if CELERITY_ENABLE_MPI
	// The same MPI session must still be available for a retry.
	int initialized = 0;
	int finalized = 0;
	MPI_Initialized(&initialized);
	MPI_Finalized(&finalized);
	if(initialized == 0 || finalized != 0) return EXIT_FAILURE;
	if(mode == "partial" && !reject_partial_initialization(argc, argv)) return EXIT_FAILURE;
#else
	if(mode == "partial") return EXIT_FAILURE;
#endif

	if(mode == "exit") return EXIT_SUCCESS;
	if(mode == "retry" || mode == "partial") {
		celerity::queue q;
		q.submit([](celerity::handler& cgh) { cgh.host_task(celerity::on_master_node, [] {}); });
		q.wait();
	} else if(mode != "shutdown") {
		return EXIT_FAILURE;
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
