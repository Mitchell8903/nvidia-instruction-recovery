// task: Pre-compute affine gap penalty tables in constant memory (float, protein)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_LENGTH 256

const __device__ float gap_penalty = -10.0f;

extern "C" __global__ void kernel_entry(
    const char* seq1,
    const char* seq2,
    float* out)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= MAX_LENGTH) return;

    for (int col = 0; col < MAX_LENGTH; ++col)
    {
        float score = 0.0f;
        if (seq1[row] == seq2[col])
        {
            score = 5.0f; // Match
        }
        else
        {
            score = -4.0f; // Mismatch
        }

        out[row * MAX_LENGTH + col] = max(score, gap_penalty);
    }
}
