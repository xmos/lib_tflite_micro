#pragma once

// Maximum number of threads for XCore
#define XCORE_MAX_NUM_THREADS 5

// VX4B toolchain detection, to be removed in the future
#if defined(__riscv_xxcore) && !defined(__VX4B__)
#define __VX4B__ 1
#endif

// Function pointer group availability
#ifndef HAS_FPTRGROUP
#if defined(__xcore__) || defined(__riscv_xxcore)
#define HAS_FPTRGROUP 1
#else
#define HAS_FPTRGROUP 0
#endif
#endif

// chanend_t for C and XC (device builds only; not for assembly sources)
#if defined(__XC__)
typedef chanend chanend_t;
#elif (defined(__xcore__) || defined(__riscv_xxcore)) && !defined(__ASSEMBLER__)
#include <xcore/chanend.h>
#endif

// XC backward compatibility
#ifdef __XC__
#define UNSAFE unsafe
#else
#define UNSAFE /**/
#endif

// C linkage for C++ and XC:
//   C_API_START/C_API_END  block form, C++ and XC (preferred for headers)
//   C_API                  per declaration, C++ only (XC rejects this form)
#ifndef C_API
#if defined(__cplusplus)
#define C_API extern "C"
#else
#define C_API
#endif
#endif

#ifndef C_API_START
#if defined(__cplusplus) || defined(__XC__)
#define C_API_START extern "C" {
#define C_API_END   }
#else
#define C_API_START
#define C_API_END
#endif
#endif
