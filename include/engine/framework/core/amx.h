#pragma once

// Fork patch: run-time Intel AMX detection for the fork's AMX paths, which are on by default where the CPU has AMX.
//
// A path runs on AMX only when all of these hold, decided at run time (one binary serves CPUs with and without AMX):
//   - CPUID leaf 7 reports AMX-TILE plus AMX-INT8 (Q8_0 weights) or AMX-BF16 and AVX512-BF16 (BF16 tiles);
//   - on Linux the kernel grants the tile state (arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)); elsewhere the OS
//     has enabled it in XCR0 (bits 17/18, XTILECFG/XTILEDATA), as Windows does by itself;
//   - AUDIOCPP_AMX is not 0 (the switch for every AMX path) and the path's own variable is not 0.
// Otherwise the stock path runs, silently. ggml-cpu/fa-amx.h repeats this check, since ggml cannot include this header.

#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#define AUDIOCPP_AMX_CPUID 1
#endif
#if defined(__x86_64__) && defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace engine::core::amx {

enum class Switch { Default, Off, On };

// unset -> Default; "", "0", "off", "false", "no", "none" -> Off; anything else -> On
inline Switch env_switch(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr) {
        return Switch::Default;
    }
    for (const char * off : {"", "0", "off", "false", "no", "none", "OFF", "FALSE", "NO", "NONE"}) {
        if (std::strcmp(e, off) == 0) {
            return Switch::Off;
        }
    }
    return Switch::On;
}

struct CpuFeatures {
    bool tile = false;
    bool int8 = false;
    bool bf16 = false;
    bool avx512_bf16 = false;
};

inline const CpuFeatures & cpu() {
    static const CpuFeatures features = [] {
        CpuFeatures f;
#ifdef AUDIOCPP_AMX_CPUID
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
            f.bf16 = (d >> 22) & 1;
            f.tile = (d >> 24) & 1;
            f.int8 = (d >> 25) & 1;
        }
        if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) {
            f.avx512_bf16 = (a >> 5) & 1;
        }
#endif
        return f;
    }();
    return features;
}

// Linux: ask the kernel for the AMX tile data state once per process (idempotent; ggml's AMX buffer asks too).
// Other x86-64 systems (Windows) enable the tile state themselves when they support it: read XCR0.
inline bool tile_permission() {
#if defined(__x86_64__) && defined(__linux__)
    static const bool granted = syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */, 18 /* XFEATURE_XTILEDATA */) == 0;
    return granted;
#elif defined(AUDIOCPP_AMX_CPUID)
    static const bool enabled = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d) || !((c >> 27) & 1)) {
            return false;  // no OSXSAVE: xgetbv unusable
        }
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        return (lo & 0x60000u) == 0x60000u;
    }();
    return enabled;
#else
    return false;
#endif
}

// AUDIOCPP_AMX=0 turns every AMX path off, including the ones named by their own variables.
inline bool switched_off() {
    return env_switch("AUDIOCPP_AMX") == Switch::Off;
}

// AMX-INT8 tiles usable (the AMX weight buffer for Q8_0 matrices)
inline bool int8_available() {
    const CpuFeatures & f = cpu();
    return !switched_off() && f.tile && f.int8 && tile_permission();
}

// AMX-BF16 tiles usable (flash attention, HiFT convolutions)
inline bool bf16_available() {
    const CpuFeatures & f = cpu();
    return !switched_off() && f.tile && f.bf16 && f.avx512_bf16 && tile_permission();
}

// The decision of ggml-cpu/fa-amx.h: AMX-BF16 flash attention for attention that does not ask for F32 precision.
// GGML_FA_AMX=0 turns it off; unset or 1 means on where the CPU has AMX-BF16.
inline bool flash_attention_enabled() {
    return env_switch("GGML_FA_AMX") != Switch::Off && bf16_available();
}

}  // namespace engine::core::amx
