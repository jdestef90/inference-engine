#include <m1infer/metal/shared_event_sync.hpp>

#import <Foundation/Foundation.h>
#include <Metal/Metal.h>

#include <stdexcept>

namespace m1infer::metal {

struct SharedEventSync::Impl {
    id<MTLSharedEvent> event = nil;
};

SharedEventSync::SharedEventSync(void* device) : impl_(std::make_unique<Impl>()) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    impl_->event = [dev newSharedEvent];
    if (impl_->event == nil) {
        throw std::runtime_error("SharedEventSync: failed to create MTLSharedEvent");
    }
}

SharedEventSync::~SharedEventSync() = default;

std::uint64_t SharedEventSync::next_value() {
    return ++next_value_;
}

void SharedEventSync::signal(std::uint64_t value) {
    impl_->event.signaledValue = value;
}

void SharedEventSync::encode_signal(void* command_buffer, std::uint64_t value) {
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    [cmd encodeSignalEvent:impl_->event value:value];
}

void SharedEventSync::encode_wait(void* command_buffer, std::uint64_t value) {
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    [cmd encodeWaitForEvent:impl_->event value:value];
}

std::uint64_t SharedEventSync::signalled_value() const {
    return impl_->event.signaledValue;
}

} // namespace m1infer::metal
