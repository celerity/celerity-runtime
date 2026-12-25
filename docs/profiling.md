---
id: profiling
title: Profiling Queue Submissions
sidebar_label: Profiling
---

Use submission profiling to measure the performance of its command group. Tracks the call to
`queue::submit` through scheduling, data movement, device execution and local completion.
It is opt-in, as there is some performance overhead.

*Note:* The event and analysis APIs are experimental.

## Measuring a Submission

```cpp
#include <celerity.h>
#include <cstdio>

namespace cx = celerity::experimental;

int main() {
    cx::enable_profiling(); // before the runtime starts (i.e. usually queue creation)
    celerity::queue q;
    celerity::buffer<int, 1> buf(4096);
    auto event = q.submit([&](celerity::handler& cgh) {
        celerity::accessor out{buf, cgh, celerity::access::one_to_one{}, celerity::write_only, celerity::no_init};
        cgh.parallel_for(buf.get_range(), [=](celerity::item<1> i) { out[i] = 42; });
    });

    // Submit more work here. All nodes must make the following call for the same submission.
    const auto all = cx::aggregate_event(event);
    const auto local = event.get_profiling_info(); // complete after aggregation
    if(local.node_id == 0) {
        const auto execution = all.command_end - all.command_start;
        if(const auto t = execution.median()) {
            std::printf("Median device execution window across %zu nodes = %.1f ns\n", execution.num_readings(), t->count());
        }
    }
}
```

Profiling applies to every queue of the Celerity runtime. Call `cx::enable_profiling()` before `celerity::runtime::init`
and before constructing the first buffer, queue or host object. Once the runtime starts, the setting and the clock mode
are fixed. A later call that asks for a different setting throws `std::logic_error`.

**Make the same call on every node, or on none of them.** The runtime compares the requests of all nodes when it starts
and throws `std::logic_error` on every node if they differ. After such a failure, all nodes may retry with matching
settings. The failed attempt consumes the profiling request, so call `enable_profiling` again before retrying if you
want profiling. Calling `celerity::runtime::shutdown()` ends the MPI session. Trying to start the runtime again after
shutdown throws `std::logic_error`.

A profile is limited to what a given system can measure. Kernels on a device without `sycl::aspect::queue_profiling`
report their host-side timestamps but no device timestamps, and the runtime logs a warning at startup. A dry run
profiles the scheduling of its single process and reports no execution.

When profiling is disabled, `submit` returns an empty `cx::local_event`. Its `valid()` returns false.
Querying or aggregating an empty event throws `std::logic_error`. Diagnostic settings such as
[`CELERITY_PROFILE_KERNEL` and Tracy](configuration.md#environment-variables-for-debugging-and-profiling)
can enable backend timing independently. However, `cx::enable_profiling()` is required to obtain submission profiles.

## Reading Local Results

A `cx::local_event` is a copyable handle. Dropping the handle does not wait. A retained event can still be read after
the queue is destroyed and after Celerity has pruned the corresponding graph nodes, so it remains safe to access.

```cpp
const auto profile = event.get_profiling_info();
for(const auto& launch : profile.kernels) {
    if(launch.command_start) { // empty if the device cannot profile its queue
        const auto elapsed = *launch.command_end - *launch.command_start;
        // Inspect elapsed, launch.device_id and launch.launch_index here.
    }
}
```

`get_profiling_info()` waits until this node has completed its part of the submission. The query performs no collective
operation and inserts no synchronization into the queue. While local work is pending, call it on the application thread,
because it flushes the scheduler lookahead of this node. Even on a node with no local commands, completion follows the
scheduling of earlier commands, including sends needed by other nodes.

If work depends on another node, that node must also make progress. Calling `get_profiling_info()` on every node for the
same submission releases the necessary work. If only some nodes query the event, call `cx::flush(q)` on every node first
or use `cx::aggregate_event(event)` collectively.

`try_get_profiling_info()` returns `std::nullopt` while local work is pending. It never flushes the scheduler, so
**polling alone can potentially wait indefinitely** for a submission that the scheduler still holds back.

The first query after completion reads the SYCL events and caches their timestamps across handle copies. Concurrent
readers share this work. Each successful query returns a copy of the `cx::event_profile`. A native query failure is
cached and reported to each caller. Retaining an unread event keeps one backend event per launch alive.  
Consuming results periodically bounds memory use (although it is generally very small). Trace logging and full Tracy
instrumentation may query a kernel's timings earlier. If that query fails, diagnostics omit the duration and profile
readers receive the cached exception.

### Profiling Information Provided

Profiles always include the Celerity `task_id` and `node_id` (MPI rank). Each timestamp is optional. An empty timestamp
means the stage did not occur or could not be measured on a given node. For stages with multiple operations, the window
spans the earliest start and the latest end. Windows can overlap and include gaps between operations.

| Field | Meaning |
| --- | --- |
| `submit` | Entry into the profiled submission, before invoking the command group function. |
| `task_build_begin`, `task_build_end` | Task creation and dependency analysis on the application thread. |
| `command_build_begin`, `command_build_end` | Generation of local commands on the scheduler thread. |
| `instruction_build_begin`, `instruction_build_end` | First through last local command compilation. Scheduler lookahead can delay the first compilation. |
| `copy_begin`, `copy_end` | Local copy instructions, including staging and movement between memories. |
| `network_begin`, `network_end` | Payload sends and receives, including split receives and reduction gathers. |
| `transfer_begin`, `transfer_end` | Combined window covering both local copies and network transfers. |
| `kernel_submit_begin`, `kernel_submit_end` | Host calls to the underlying SYCL queue's `submit`, measured on the actual submission thread. |
| `command_submit`, `command_start`, `command_end` | SYCL event profiling times for device kernels. Earliest submission, earliest start and latest end across launches. |
| `host_task_start`, `host_task_end` | Execution of [host tasks](host-tasks.md) on host worker threads. |
| `complete` | The executor has received the final instruction batch and retired all local instructions for this submission. |

The fields `command_submit`, `command_start` and `command_end` are `cx::device_timestamp` values from SYCL event
profiling. All other timestamps, including `command_build_begin` and `command_build_end`, are `cx::host_timestamp`
values from the host's steady clock. Both types use `std::chrono::time_point` with nanosecond units. Actual clock
resolution depends on the system. Two timestamps of the same type subtract to `std::chrono::nanoseconds`. Subtracting or
comparing a host and a device timestamp does not compile, because the two clocks are unrelated unless they have been
calibrated. See [Choosing A Clock](#choosing-a-clock).

Transfer windows run from instruction issue to observed completion. They include queueing and polling delays. They
exclude control messages. Note that transfer times are attributed to the submission that needs the data. A node may send
data for a task that executes entirely elsewhere. A reduction that gets finalized on a later read contributes that work
to the reader. A node with no local commands still reports submission, task and command generation, and completion.

A submission can launch several kernels on a node, for instance when using multiple devices or oversubscription.
`profile.kernels` contains one `cx::kernel_profile` per launch in instruction generation order. It includes the local
`device_id`, a zero-based `launch_index` and three host timestamps. The times `kernel_submit_begin` and
`kernel_submit_end` enclose the SYCL submission, and `complete` is when the executor observed that the launch had
finished. The launch executed between the first and the last of these. The profile also includes the SYCL timestamps
`command_submit`, `command_start` and `command_end`, and their original unsigned values `raw_command_submit`,
`raw_command_start` and `raw_command_end`. If the device lacks queue profiling, the three device timestamps are empty
and the raw counters are zero.

## Aggregating Across Nodes

`cx::aggregate_event(event)` performs cluster-wide profiling data aggregation. It needs to be callend on the application
thread for the same submission in the same order on every node, including nodes with no local work. It returns a
`cx::aggregated_event` on each node. A pending submission can cause a scheduler flush, so this should be postponed
outside of the critical path. Aggregation waits for that submission and exchanges results on a dedicated communicator.
It does not insert an epoch or call `queue::wait`. Mismatched submissions are rejected on all participating nodes.

Every node receives the profiles of all nodes. To batch several submissions, pass them to `cx::aggregate_events` in the
same order on every node. It returns one `cx::aggregated_event` per submission. On multiple nodes a nonempty batch takes
two MPI collectives if all submissions have completed everywhere and three otherwise. An empty batch is still collective
and returns an empty vector.

If a native query fails during aggregation, the node that encountered the error rethrows the exception. The other nodes
throw `std::runtime_error`. All nodes can continue with the next collective.

```cpp
const auto events = cx::aggregate_events({first_iteration, last_iteration});
```

The result exposes the same fields as the local profile. Each is a `cx::aggregate_timestamp` of host or device
timestamps. `values()` returns one optional reading per node in rank order and `num_readings()` counts the present
entries. With shared clocks, `first()` and `last()` return the earliest and the latest reading on any node. Use
`profiles()` to retrieve each original profile, including its kernel launches. Reading statistics or subtracting
timestamps accesses the profiles directly. Keeping even one `aggregate_timestamp` alive retains all node profiles and
kernel launches of that submission. To store just one reading per node over many iterations, copy the values with `auto
ends = all.command_end.values();`.

On a named aggregate, `values()` and `profiles()` return references to its vectors. The first call to `values()` on a
timestamp builds and caches that column. Calling either accessor directly on a temporary returns an owning vector, so a
range-based loop over `(all.complete - all.submit).values()` is safe.

In C++20, name the aggregate or batch before indexing into it. Indexing a temporary vector returns a reference that can
dangle before the loop starts. A loop initializer keeps the result alive.

```cpp
for(const auto all = cx::aggregate_event(event); const auto& launch : all.profiles()[0].kernels) {
    // Inspect launches on node zero.
}
```

Subtracting two aggregate timestamps of the same type yields a `cx::aggregate_duration` with one interval for each node
on which both stages occurred. Its `min()`, `max()`, `mean()` and `median()` skip the other nodes and return an empty
optional when no node has a value. `mean()` and `median()` return floating-point nanoseconds. Within one submission,
subtraction uses the same endpoints as `values()`. In particular, device intervals retain the per-launch corrections
described [below](#comparing-host-and-device-timestamps), even if a correction changes which launch started first or
ended last. The `raw_command_*` fields on each launch preserve the original SYCL readings. With local clocks, the two
sets of readings coincide.

For a single launch, the same correction applies to start and end, preserving the execution duration. For two different
launches, an interval between their end times includes the difference of the two corrections. This can matter for short
iterations. To measure a device-clock interval directly, subtract the `raw_command_end` counters of the two launches on
the same node, or use local clocks. Select the launches by the operation you want to measure. The last entry in
`kernels` need not be the last to finish.

For throughput, retain two events in a loop and aggregate them **after** submitting the loop. The subtraction keeps the
two endpoints on the same node even if the fastest node changes between iterations.

```cpp
const auto events = cx::aggregate_events({first_iteration, last_iteration});
const auto elapsed = events[1].command_end - events[0].command_end;
if(auto median = elapsed.median()) {
    const auto time_per_iteration = *median / (num_iterations - 1); // num_iterations >= 2
}
```

See the [complete profiling example](https://github.com/celerity/celerity-runtime/tree/master/examples/profiling)
for a loop that measures both iteration time and transfers to a host task.

## Choosing a Clock

There are two types of clock measurements available.

**Shared clocks** are the default and more convenience-focused option. Timestamps estimate the time since profiling
started on node zero, so readings of different nodes can be compared. Runtime startup samples offsets from node zero
using eight round trips per peer. It also warms up a profiling queue and submits eight timed markers on each local
device that supports queue profiling. Each node uses the shortest round trip and the narrowest host submission interval
for its backend clock. Calibration can be expensive, so start the runtime outside the profiled region of interest.

`profile.calibration` records the calibration age at submission and estimated `host_uncertainty` and
`device_uncertainty`. The host estimate is half the shortest round trip to node zero, or zero on node zero. The device
estimate adds half the narrowest host submission interval. Both describe the sampling intervals at the time of
calibration. Add `host_origin` to the time since epoch of a host timestamp to recover the original steady-clock reading.
`device_origin` estimates the unsigned SYCL counter at shared time zero.

To refresh the estimates, call `cx::recalibrate_profiling_clocks(q)` collectively on the application thread.

Directly subtracting two shared timestamps across a recalibration includes any change of clock origin. Subtracting
aggregate timestamps of one clock removes that change on each node while retaining per-launch corrections. Comparisons
involving `to_host_time()` use the estimated positions on the shared timeline.

**Local clocks** skip the clock sampling. Select them when enabling profiling.

```cpp
cx::enable_profiling(cx::profiling_clock::local);
```

Host timestamps are then readings of the local steady clock, and device timestamps are the values that SYCL
reports. The epochs differ across nodes and between the two clocks on the same node. `first()` and `last()` of an
aggregate timestamp throw `std::logic_error`, because readings of different nodes cannot be ordered. Intervals on
each node remain available by subtraction. Recalibration requires shared clocks.

SYCL reports an unsigned 64-bit counter. The local `device_timestamp` stores its bits as signed
nanoseconds. If the counter crosses `2^63`, the signed reading wraps from positive to negative.
Subtract the timestamps directly to measure elapsed time or determine their order. Celerity takes
the difference modulo `2^64` before interpreting it as a signed interval, assuming the actual interval
is shorter than `2^63` nanoseconds. At this boundary a direct
comparison orders the signed readings incorrectly and subtracting `time_since_epoch()` values can overflow.

### Comparing Host and Device Timestamps

With shared clocks, `profile.to_host_time(t)` places a device timestamp on the host timeline, and
`to_host_time()` does the same for an aggregate device timestamp. Both throw `std::logic_error` with local clocks.

```cpp
for(const auto& launch : profile.kernels) {
    if(launch.command_start && launch.command_submit) {
        const auto queued = *launch.command_start - *launch.command_submit;
        // Estimated queue delay for this launch. A correction can make it zero.
    }
}
const auto observed = all.complete - all.command_end.to_host_time(); // one interval per node
```

Measure queue delay from the SYCL submission timestamp of the same launch. A kernel can start before
the host's `submit` call returns, and the last host call can belong to another launch entirely.

The conversion is explicit because its result is an estimate. Its accuracy depends on the SYCL implementation.

- The calibration samples a temporary queue once. A device clock that runs faster or slower than the host
  clock drifts away from it afterwards, and a recalibration cannot observe the queues that execute kernels.
- AdaptiveCpp on CUDA computes `command_start` and `command_end` from a reference taken when the queue was
  created and the time that the device reports to have elapsed since. On a new queue these values can be a few
  microseconds ahead of the host clock. As the queue ages they fall behind it, by 3 to 50 µs per second on the
  GPUs we measured. They are also quantized, because CUDA reports elapsed time as a single-precision number
  of milliseconds. Resolution is about 4 µs after one minute and 250 µs after one hour. `command_submit` is a host
  clock reading and is not affected, so the raw interval from `command_submit` to `command_start` changes by
  the same amount and can turn negative.
- The runtime assumes that all devices of a node share a timebase, which SYCL guarantees for devices of one
  backend. This has not been verified with DPC++.

To bound these errors, shared device timestamps are reconciled with what the host observed for each launch.
`command_submit` is confined to the submission interval. The runtime shifts `command_start` and `command_end`
together to keep the launch between `command_submit` and the launch's `complete` timestamp whenever possible.
`kernel_profile::device_clock_correction` reports this shift. The measured execution duration is preserved.
If it exceeds the available interval, the start is set to `command_submit` and the end can fall **after**
`complete`. The resulting observed delay can then be negative. With local clocks the runtime leaves all
SYCL readings unchanged.
