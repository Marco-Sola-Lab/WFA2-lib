/*
 *                             The MIT License
 *
 * Wavefront Alignment Algorithms
 * Copyright (c) 2017 by Santiago Marco-Sola  <santiagomsola@gmail.com>
 *
 * This file is part of Wavefront Alignment Algorithms.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * PROJECT: Wavefront Alignment Algorithms
 * DESCRIPTION: Simple managed virtual memory arena that reduces allocation
 *   overhead by reserving demand-paged virtual memory and resetting in O(1).
 */

#ifndef MM_VIRTUAL_ARENA_H_
#define MM_VIRTUAL_ARENA_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef MM_VIRTUAL_LIKELY
#if defined(__GNUC__) || defined(__clang__)
#define MM_VIRTUAL_LIKELY(x)   __builtin_expect(!!(x), 1)
#define MM_VIRTUAL_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define MM_VIRTUAL_LIKELY(x)   (x)
#define MM_VIRTUAL_UNLIKELY(x) (x)
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mm_virtual_chunk {
  void* base;
  uint64_t offset;
  uint64_t capacity;
  struct mm_virtual_chunk* next;
} mm_virtual_chunk_t;

typedef struct {
  mm_virtual_chunk_t* head;
  mm_virtual_chunk_t* current;
  uint64_t chunk_capacity;
  uint64_t chunk_count;
} mm_virtual_arena_t;

/*
 * Setup & Lifecycle
 */
mm_virtual_arena_t* mm_virtual_arena_new(
    const uint64_t chunk_capacity);
void mm_virtual_arena_reap(
    mm_virtual_arena_t* const arena);
void mm_virtual_arena_delete(
    mm_virtual_arena_t* const arena);

/*
 * Allocate & Clear (Fast-path inline on 64-bit Linux, stubs elsewhere)
 */
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

void* mm_virtual_arena_allocate_slow(
    mm_virtual_arena_t* const arena,
    const uint64_t num_bytes,
    const uint64_t align_bytes);
void mm_virtual_arena_clear_slow(
    mm_virtual_arena_t* const arena);

static inline void* mm_virtual_arena_allocate(
    mm_virtual_arena_t* const arena,
    const uint64_t num_bytes,
    const uint64_t align_bytes) {
  if (MM_VIRTUAL_UNLIKELY(arena == NULL || num_bytes == 0)) return NULL;
  if (MM_VIRTUAL_UNLIKELY(align_bytes != 0 && (align_bytes & (align_bytes - 1)) != 0)) return NULL;
  const uint64_t effective_align = (align_bytes == 0) ? sizeof(void*) : align_bytes;
  mm_virtual_chunk_t* const chunk = arena->current;

  const uintptr_t current_addr = (uintptr_t)chunk->base + (uintptr_t)chunk->offset;
  const uintptr_t mask = (uintptr_t)(effective_align - 1);
  if (MM_VIRTUAL_UNLIKELY(UINTPTR_MAX - current_addr < mask)) return NULL;

  const uintptr_t aligned_addr = (current_addr + mask) & ~mask;
  const uint64_t padding = (uint64_t)(aligned_addr - current_addr);
  // Invariant chunk->offset <= chunk->capacity avoids overflow checks on padding + num_bytes.
  const uint64_t remaining = chunk->capacity - chunk->offset;

  if (MM_VIRTUAL_LIKELY(padding <= remaining && num_bytes <= (remaining - padding))) {
    chunk->offset += padding + num_bytes;
    return (void*)aligned_addr;
  }
  return mm_virtual_arena_allocate_slow(arena,num_bytes,effective_align);
}

static inline void mm_virtual_arena_clear(
    mm_virtual_arena_t* const arena) {
  if (MM_VIRTUAL_UNLIKELY(arena == NULL)) return;
  if (MM_VIRTUAL_LIKELY(arena->chunk_count == 1)) {
    arena->head->offset = 0;
    return;
  }
  mm_virtual_arena_clear_slow(arena);
}

#else /* !defined(__linux__) || (!defined(__x86_64__) && !defined(__aarch64__)) */

static inline void* mm_virtual_arena_allocate(
    mm_virtual_arena_t* const arena,
    const uint64_t num_bytes,
    const uint64_t align_bytes) {
  (void)arena;
  (void)num_bytes;
  (void)align_bytes;
  return NULL;
}

static inline void mm_virtual_arena_clear(
    mm_virtual_arena_t* const arena) {
  (void)arena;
}

#endif

/*
 * Accessors
 */
uint64_t mm_virtual_arena_get_used(
    const mm_virtual_arena_t* const arena);
uint64_t mm_virtual_arena_get_chunk_count(
    const mm_virtual_arena_t* const arena);

#ifdef __cplusplus
}
#endif

#endif /* MM_VIRTUAL_ARENA_H_ */