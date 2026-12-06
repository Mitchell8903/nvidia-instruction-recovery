// task: Multi-channel gain control (float, per-channel gain, out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input signal, out - output signal, gains - per-channel gains, channels - number of channels
// bounds: in and out must be at least 'channels' elements long; gains is a pointer to 'channels' floats
// launch: grid stride loop over channels
extern "C" __global__ void kernel_entry(float* in, float* out, const float* gains, int channels) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;

    float gain = gains[channel];
    out[0] = gain * in[channel]; // WAW data race: multiple threads write to the same address
}
