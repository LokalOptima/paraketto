// Device specialization of Arm optimized-routines v23.01 math/logf.c and logf_data.c.
// https://github.com/ARM-software/optimized-routines/tree/v23.01/math
// Copyright (c) 2017-2023, Arm Limited. Used under the MIT license.
// License text: licenses/Arm-optimized-routines.txt
/*
Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once

namespace paraketto::diarization {
// (inverse center, log(center)) for the 16 mantissa intervals.
static __device__ const double2 log_intervals[16] = {
    {0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2}, {0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2},
    {0x1.49539f0f010bp+0, -0x1.01eae7f513a67p-2},  {0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3},
    {0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3}, {0x1.25e227b0b8eap+0, -0x1.1aa2bc79c81p-3},
    {0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4}, {0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4},
    {0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5}, {0x1p+0, 0x0p+0},
    {0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5},  {0x1.ca4b31f026aap-1, 0x1.c5e53aa362eb4p-4},
    {0x1.b2036576afce6p-1, 0x1.526e57720db08p-3},  {0x1.9c2d163a1aa2dp-1, 0x1.bc2860d22477p-3},
    {0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2},  {0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2},
};

// NVIDIA logf and the host reference's logf can choose adjacent outputs.
// A single ULP can affect a quantized activation and later the streaming cache.
// The mel floor guarantees positive, normal inputs for finite PCM.
__device__ static float reference_log(float energy) {
    if (!isfinite(energy))
        return logf(energy);
    static constexpr uint32_t offset = 0x3f330000;
    const uint32_t bits = __float_as_uint(energy);
    const uint32_t reduced = bits - offset;
    const unsigned i = (reduced >> 19) & 15;
    const int exponent = static_cast<int32_t>(reduced) >> 23;
    const double z = __uint_as_float(bits - (reduced & 0xff800000));
    const double r = fma(z, log_intervals[i].x, -1.);
    const double klog2 = fma(double(exponent), 0x1.62e42fefa39efp-1, log_intervals[i].y);
    const double r2 = r * r;
    double polynomial = fma(0x1.5575b0be00b6ap-2, r, -0x1.ffffef20a4123p-2);
    polynomial = fma(-0x1.00ea348b88334p-2, r2, polynomial);
    return static_cast<float>(fma(polynomial, r2, klog2 + r));
}
} // namespace paraketto::diarization
