// task: Time-domain pitch detection using AMDF (Average Magnitude Difference Function) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[0:N-1]: input signal, fs: sampling frequency, maxPitchPeriod: maximum expected pitch period in samples
// bounds: N > 0, maxPitchPeriod <= N/2
// launch: threadsPerBlock = 32, blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock

extern "C" __global__ void kernel_entry(float* x, float fs, int N, int maxPitchPeriod, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int pid = bid * blockDim.x + tid;

    if (pid >= N) return;

    float minAMDF = 0.0f;
    int minPeriod = -1;

    for (int period = 2; period <= maxPitchPeriod; ++period) {
        float amdf = 0.0f;
        for (int k = period; k < N; k += period) {
            amdf += fabsf(x[k] - x[k - period]);
        }
        amdf /= N / period;

        if (minPeriod == -1 || amdf < minAMDF) {
            minAMDF = amdf;
            minPeriod = period;
        }
    }

    if (tid % 2 == 0) __syncthreads();

    output[pid] = fs / minPeriod;
}
