// task: Needleman-Wunsch with length normalization for score comparison (float, score / length of alignment)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_ptrA - pointer to sequence A, d_ptrB - pointer to sequence B,
//         d_score - pointer to the scores array, d_normScore - pointer to normalized scores array,
//         lenA - length of sequence A, lenB - length of sequence B
// bounds: lenA and lenB are non-negative integers
// launch: gridDim.x * blockDim.x must be at least max(lenA, lenB)
extern "C" __global__ void kernel_entry(const float* d_ptrA, const float* d_ptrB,
                                         float* d_score, float* d_normScore,
                                         int lenA, int lenB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= lenA || idx >= lenB) return;

    float score = 0.0f;
    for (int i = 0; i <= lenB; ++i) { // Injected out-of-bounds read
        score += d_ptrA[idx] * d_ptrB[i];
    }

    d_score[idx] = score / max(lenA, lenB);
    __syncthreads();

    if (threadIdx.x == 0) {
        float sumScore = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sumScore += d_score[i];
        }
        d_normScore[blockIdx.x] = sumScore / lenA;
    }
}
