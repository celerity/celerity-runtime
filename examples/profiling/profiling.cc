#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include <celerity.h>


namespace cx = celerity::experimental;
using microseconds = std::chrono::duration<double, std::micro>;

int main() {
	constexpr size_t size = 4096;
	constexpr int iterations = 10;
	int sum = 0;
	cx::enable_profiling(); // before the runtime starts
	celerity::queue q;
	celerity::buffer<int, 1> data(size);
	q.submit([&](celerity::handler& cgh) {
		celerity::accessor out{data, cgh, celerity::access::one_to_one{}, celerity::write_only, celerity::no_init};
		cgh.parallel_for(data.get_range(), [=](celerity::item<1> i) { out[i] = 0; });
	});

	// Sample two iterations without synchronizing inside the loop.
	const auto increment = [&] {
		return q.submit([&](celerity::handler& cgh) {
			celerity::accessor values{data, cgh, celerity::access::one_to_one{}, celerity::read_write};
			cgh.parallel_for(data.get_range(), [=](celerity::item<1> i) { ++values[i]; });
		});
	};
	const auto first = increment();
	for(int i = 1; i < iterations - 1; ++i) {
		increment();
	}
	const auto last = increment();
	const auto read = q.submit([&](celerity::handler& cgh) {
		celerity::accessor values{data, cgh, celerity::access::all{}, celerity::read_only_host_task};
		cgh.host_task(celerity::on_master_node, [=, &sum] {
			for(size_t i = 0; i < size; ++i) {
				sum += values[i];
			}
		});
	});

	// Aggregate all three submissions in one exchange on every node, then print once. Every aggregate also contains the original node profiles.
	const auto events = cx::aggregate_events({first, last, read});
	const auto& begin = events[0];
	const auto& end = events[1];
	const auto& gathered = events[2];
	const auto local = last.get_profiling_info(); // this node's part, complete after aggregation
	if(local.node_id == 0) {
		std::cout << std::fixed << std::setprecision(2);
		// In a dry run the runtime builds the commands, but never executes the host task that computes the checksum.
		if(end.kernel_submit_begin.num_readings() == 0 && gathered.host_task_end.num_readings() == 0) {
			const auto scheduling = end.command_build_end - end.submit;
			if(const auto median = scheduling.median()) {
				std::cout << "Dry run, submission to command generation = " << microseconds(*median).count() << " us\n";
			}
			return EXIT_SUCCESS;
		}

		// Subtraction yields one interval per node, each measured by that node's own clock.
		const auto elapsed = end.command_end - begin.command_end;
		const auto transfers = gathered.transfer_end - gathered.transfer_begin;
		// Host and device clocks differ. With the default shared clocks, a device timestamp can be placed on the host timeline as an estimate.
		const auto retirement = end.complete - end.command_end.to_host_time();
		if(const auto median = elapsed.median()) {
			std::cout << "Median time per iteration across " << elapsed.num_readings() << " nodes = " << microseconds(*median).count() / (iterations - 1)
			          << " us\n";
		}
		if(const auto longest = transfers.max()) { std::cout << "Longest local transfer window = " << microseconds(*longest).count() << " us\n"; }
		if(const auto longest = retirement.max()) {
			std::cout << "Longest delay between the end of device execution and completion = " << microseconds(*longest).count() << " us\n";
		}
		std::cout << "Device launches on node 0 in the last iteration = " << local.kernels.size() << '\n';
		if(sum != static_cast<int>(size) * iterations) { return EXIT_FAILURE; }
	}
	return EXIT_SUCCESS;
}
