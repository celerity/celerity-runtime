#pragma once

#include "pilot.h"

#include <memory>
#include <vector>


namespace celerity::detail {

class instruction;
struct submission_profile;

/// A topologically ordered batch from the instruction generator.
struct instruction_batch {
	std::vector<const instruction*> instructions;
	std::vector<outbound_pilot> pilots;
};

/// Attributes a batch to a profiled submission, which can emit multiple batches including an empty final one.
/// The executor can queue this information separately to keep the size of an ordinary submission independent of profiling.
struct batch_profile {
	std::shared_ptr<submission_profile> profile = nullptr; ///< Empty if no event tracks this batch.
	bool last = false; ///< No further batches will follow for this profile. Instructions in earlier batches may still be executing.
};

} // namespace celerity::detail
