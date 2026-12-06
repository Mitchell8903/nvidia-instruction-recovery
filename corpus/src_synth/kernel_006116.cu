// task: Batched calculation of square roots in GF(p) using Tonelli-Shanks algorithm.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of numbers to calculate square roots for, output: output array to store results, prime: prime number p for GF(p), count: number of elements in the arrays
// bounds: input and output arrays must be at least 'count' elements long, prime must be a valid prime number
// launch: gridDim.x * blockDim.x >= count

extern "C" __global__ void kernel_entry(int* input, int* output, int prime, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        int value = input[idx];
        if (value < 0 || value >= prime) {
            output[idx] = -1; // Invalid input
        } else {
            int s = __builtin_popcountll(prime - 1);
            int t = 1;
            while (__builtin_popcountll(t * t % prime) > 1) {
                t++;
            }
            long long x = value, b = t, g = (t * t % prime), r = s;
            // Removed __syncthreads() here
            while (g != 1) {
                if ((g & 2) == 0) {
                    t = (t * t) % prime;
                    r -= 1;
                } else {
                    long long m = 1;
                    for (m = 1; (r & 1) == 1; m++) {
                        r >>= 1;
                    }
                    long long v = b, tmp = g;
                    for (int i = 0; i < m - 1; i++) {
                        v = (v * v) % prime;
                    }
                    b = (x * v) % prime;
                    x = (tmp * v * v) % prime;
                    t = (t * v * v) % prime;
                    r >>= 1;
                }
            }
            // Moved write before the read
            output[idx] = x == 0 ? value : -1; // Only output non-zero roots for simplicity
        }
    }
}
