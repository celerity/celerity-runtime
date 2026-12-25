#pragma once

#include "async_event.h"

#include <chrono>
#include <exception>
#include <optional>
#include <utility>

#include <sycl/sycl.hpp>


namespace celerity::detail::sycl_backend_detail {

// Only profiled kernels need the submission interval and the native timestamp cache. Copies can span several SYCL events.
template <typename Event>
class profiled_kernel_event final : public async_event_impl {
  public:
	/// `device_profiling` states whether the event stems from a queue with profiling enabled, which not every device supports.
	profiled_kernel_event(Event event, const host_time_interval submission, const bool device_profiling)
	    : m_event(std::move(event)), m_submission(submission), m_device_profiling(device_profiling) {}

	bool is_complete() override {
		return m_event.template get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
	}

	std::optional<kernel_timestamps> get_kernel_timestamps() override {
		// The executor can request diagnostic timing before the reader takes ownership of this event. Cache the full
		// result or the original exception, so a failed diagnostic query cannot look like an unsupported device.
		if(m_error) std::rethrow_exception(m_error);
		if(m_device_profiling && !m_device_times) {
			try {
				m_device_times = kernel_timestamps::device_times{m_event.template get_profiling_info<sycl::info::event_profiling::command_submit>(),
				    m_event.template get_profiling_info<sycl::info::event_profiling::command_start>(),
				    m_event.template get_profiling_info<sycl::info::event_profiling::command_end>()};
			} catch(...) {
				m_error = std::current_exception();
				throw;
			}
		}
		return kernel_timestamps{m_submission, m_device_times};
	}

	std::optional<std::chrono::nanoseconds> get_native_execution_time() override {
		const auto device = get_kernel_timestamps()->device;
		if(!device) return std::nullopt;
		return std::chrono::nanoseconds(device->command_end - device->command_start);
	}

  private:
	Event m_event;
	host_time_interval m_submission;
	bool m_device_profiling;
	std::optional<kernel_timestamps::device_times> m_device_times;
	std::exception_ptr m_error;
};

} // namespace celerity::detail::sycl_backend_detail
