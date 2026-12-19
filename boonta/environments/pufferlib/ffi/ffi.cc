#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pool.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using Stream = void*;
using Output = ffi::Result<ffi::AnyBuffer>;

constexpr int kHostToDevice = 1;
constexpr int kDeviceToHost = 2;

struct Cuda {
    int (*memcpy_async)(void*, const void*, size_t, int, Stream);
    int (*synchronize)(Stream);
    int (*pin)(void*, size_t, unsigned int);
    int (*unpin)(void*);
    const char* (*describe)(int);
};

const Cuda* cuda() {
    static const Cuda* runtime = []() -> const Cuda* {
        void* library = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
        if (!library) library = dlopen("libcudart.so", RTLD_NOW | RTLD_LOCAL);
        if (!library) return nullptr;
        static Cuda loaded;
        auto find = [&](auto& target, const char* name) {
            target = reinterpret_cast<std::decay_t<decltype(target)>>(dlsym(library, name));
            return target != nullptr;
        };
        bool complete = find(loaded.memcpy_async, "cudaMemcpyAsync") &&
                        find(loaded.synchronize, "cudaStreamSynchronize") &&
                        find(loaded.pin, "cudaHostRegister") &&
                        find(loaded.unpin, "cudaHostUnregister") &&
                        find(loaded.describe, "cudaGetErrorString");
        return complete ? &loaded : nullptr;
    }();
    return runtime;
}

struct Device {
    Stream stream;
    bool gpu;

    ffi::Error check(int code) const {
        if (code == 0) return ffi::Error::Success();
        return ffi::Error(ffi::ErrorCode::kInternal, cuda()->describe(code));
    }

    ffi::Error ready() const {
        if (!gpu || cuda()) return ffi::Error::Success();
        return ffi::Error(ffi::ErrorCode::kUnavailable, "pufferlib: libcudart not found");
    }

    ffi::Error copy(void* to, const void* from, size_t bytes, int kind) const {
        if (bytes == 0) return ffi::Error::Success();
        if (gpu) return check(cuda()->memcpy_async(to, from, bytes, kind, stream));
        std::memcpy(to, from, bytes);
        return ffi::Error::Success();
    }

    ffi::Error fetch(void* to, const ffi::AnyBuffer& from, size_t bytes) const {
        if (auto e = copy(to, from.untyped_data(), bytes, kDeviceToHost); e.failure()) return e;
        return gpu ? check(cuda()->synchronize(stream)) : ffi::Error::Success();
    }

    ffi::Error send(const std::vector<std::pair<Output*, std::pair<const void*, size_t>>>& all) const {
        for (auto& [to, from] : all) {
            if (auto e = copy((*to)->untyped_data(), from.first, from.second, kHostToDevice);
                e.failure())
                return e;
        }
        return gpu ? check(cuda()->synchronize(stream)) : ffi::Error::Success();
    }
};

struct Ticket {
    int32_t id;
    int32_t clock;
};

struct Session {
    Pool* pool;
    int32_t clock;
    std::vector<float> actions;
};

std::mutex mutex;
std::unordered_map<int32_t, Session*> sessions;
int32_t latest = 0;

Session* find(int32_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    auto found = sessions.find(id);
    return found == sessions.end() ? nullptr : found->second;
}

std::vector<std::pair<void*, size_t>> transfers(Pool* pool) {
    Buffers b = pool_buffers(pool);
    Sizes s = pool_sizes(pool);
    return {{b.observations, s.observations},
            {b.rewards, s.rewards},
            {b.terminals, s.terminals},
            {b.masks, s.masks},
            {b.logs, s.logs}};
}

ffi::Error init(Device device, ffi::AnyBuffer seed, int64_t num_envs, int64_t num_threads,
                std::string_view settings, Output handle, Output observations, Output masks) {
    if (auto e = device.ready(); e.failure()) return e;
    int32_t start = 0;
    if (auto e = device.fetch(&start, seed, sizeof(start)); e.failure()) return e;
    Pool* pool = pool_create(num_envs, num_threads, start, std::string(settings).c_str());
    if (const char* reason = pool_error(pool)) {
        std::string message(reason);
        pool_close(pool);
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, message);
    }
    if (device.gpu) {
        for (auto [data, bytes] : transfers(pool))
            if (bytes) cuda()->pin(data, bytes, 0);
    }
    pool_reset(pool);
    Ticket ticket{0, 0};
    {
        std::lock_guard<std::mutex> lock(mutex);
        ticket.id = ++latest;
        sessions[ticket.id] = new Session{pool, 0, {}};
    }
    Buffers b = pool_buffers(pool);
    Sizes s = pool_sizes(pool);
    return device.send({{&handle, {&ticket, sizeof(ticket)}},
                        {&observations, {b.observations, s.observations}},
                        {&masks, {b.masks, s.masks}}});
}

ffi::Error step(Device device, ffi::AnyBuffer handle, ffi::AnyBuffer actions, Output next,
                Output observations, Output rewards, Output terminals, Output masks, Output logs) {
    if (auto e = device.ready(); e.failure()) return e;
    Ticket ticket;
    if (auto e = device.fetch(&ticket, handle, sizeof(ticket)); e.failure()) return e;
    Session* session = find(ticket.id);
    if (!session)
        return ffi::Error(ffi::ErrorCode::kNotFound, "pufferlib: these games were closed");
    Pool* pool = session->pool;
    Buffers b = pool_buffers(pool);
    Sizes s = pool_sizes(pool);
    std::vector<float> wanted(s.actions / sizeof(float));
    if (auto e = device.fetch(wanted.data(), actions, s.actions); e.failure()) return e;
    bool repeated = ticket.clock == session->clock - 1 && wanted == session->actions;
    if (!repeated) {
        if (ticket.clock != session->clock)
            return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                              "pufferlib: only the latest state can be stepped");
        std::memcpy(b.actions, wanted.data(), s.actions);
        pool_step(pool);
        session->clock++;
        session->actions = std::move(wanted);
    }
    ticket.clock = session->clock;
    return device.send({{&next, {&ticket, sizeof(ticket)}},
                        {&observations, {b.observations, s.observations}},
                        {&rewards, {b.rewards, s.rewards}},
                        {&terminals, {b.terminals, s.terminals}},
                        {&masks, {b.masks, s.masks}},
                        {&logs, {b.logs, s.logs}}});
}

ffi::Error close(Device device, ffi::AnyBuffer handle, Output next) {
    if (auto e = device.ready(); e.failure()) return e;
    Ticket ticket;
    if (auto e = device.fetch(&ticket, handle, sizeof(ticket)); e.failure()) return e;
    Session* session = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto found = sessions.find(ticket.id);
        if (found != sessions.end()) {
            session = found->second;
            sessions.erase(found);
        }
    }
    if (session) {
        if (device.gpu) {
            for (auto [data, bytes] : transfers(session->pool))
                if (bytes) cuda()->unpin(data);
        }
        pool_close(session->pool);
        delete session;
    }
    return device.send({{&next, {&ticket, sizeof(ticket)}}});
}

#define HANDLERS(NAME, ARGUMENTS)                                                             \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                            \
        NAME##_cpu, [](auto... rest) { return NAME(Device{nullptr, false}, rest...); },       \
        ffi::Ffi::Bind() ARGUMENTS);                                                          \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                            \
        NAME##_cuda,                                                                          \
        [](Stream stream, auto... rest) { return NAME(Device{stream, true}, rest...); },      \
        ffi::Ffi::Bind().Ctx<ffi::PlatformStream<Stream>>() ARGUMENTS);

#define IN .Arg<ffi::AnyBuffer>()
#define OUT .Ret<ffi::AnyBuffer>()

HANDLERS(init, IN.Attr<int64_t>("num_envs").Attr<int64_t>("num_threads").Attr<std::string_view>(
                   "settings") OUT OUT OUT)
HANDLERS(step, IN IN OUT OUT OUT OUT OUT OUT)
HANDLERS(close, IN OUT)

}  // namespace

#define EXPORT extern "C" __attribute__((visibility("default")))

EXPORT void* pufferlib_init_cpu() { return (void*)init_cpu; }
EXPORT void* pufferlib_init_cuda() { return (void*)init_cuda; }
EXPORT void* pufferlib_step_cpu() { return (void*)step_cpu; }
EXPORT void* pufferlib_step_cuda() { return (void*)step_cuda; }
EXPORT void* pufferlib_close_cpu() { return (void*)close_cpu; }
EXPORT void* pufferlib_close_cuda() { return (void*)close_cuda; }
