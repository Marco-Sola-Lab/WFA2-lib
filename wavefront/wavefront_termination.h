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
 * AUTHOR(S): Santiago Marco-Sola <santiagomsola@gmail.com>
 * DESCRIPTION: WFA module to check for the termination of an alignment
 */

#ifndef WAVEFRONT_TERMINATION_H_
#define WAVEFRONT_TERMINATION_H_

#include "wavefront_aligner.h"

/*
 * Necessary condition for ends-free termination
 */
#define WF_TERMINATION_ENDSFREE(h,v) ((h >= text_length) || (v >= pattern_length))

/*
 * Detect alignment termination (end of alignment)
 */
bool wavefront_termination_end2end(
    wavefront_aligner_t* const wf_aligner,
    wavefront_t* const mwavefront,
    const int score,
    const int score_mod);
bool wavefront_termination_endsfree(
    wavefront_aligner_t* const wf_aligner,
    wavefront_t* const mwavefront,
    const int score,
    const int k,
    const wf_offset_t offset);

/**
 * WF-score of the best ends-free alignment reached so far. With a match score,
 * an endpoint reached at a higher score can yield a better alignment. The best
 * alignment is optimal when its WF-score is not above the current score.
 *
 * @param wf_aligner The wavefront aligner.
 * @return The WF-score including the free trailing gap (INT_MAX if none reached).
 */
int wavefront_termination_endsfree_best(
    wavefront_aligner_t* const wf_aligner);

#endif /* WAVEFRONT_TERMINATION_H_ */
