// task: Calculate Needleman-Wunsch scores (float, affine gap, PAM250)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq1     - input sequence 1 (char*), len1 - length of sequence 1 (int)
//        seq2     - input sequence 2 (char*), len2 - length of sequence 2 (int)
//        pam250   - PAM250 scoring matrix (float*), len_pam250 - number of elements in the matrix (int)
//        gap_open - gap open penalty (float)
//        gap_ext  - gap extension penalty (float)
//        scores   - output scores array (float*)
// bounds: 1 <= len1, len2 <= 32767
// launch: grid stride loop, len1 * len2 threads
extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int len1, int len2,
                                          const float* pam250, int len_pam250, float gap_open, float gap_ext,
                                          float* scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= len1 || j >= len2) {
        return;
    }

    const float* pam_row = &pam250[len_pam250 / 2];
    const float* pam_col = &pam250[(len_pam250 + len_pam250 / 2) / 2];

    float max_val = -1e9f;
    float match_val = *pam_row++ + *pam_col++;
    for (int ii = i; ii >= 0; --ii) {
        if (seq1[ii] == seq2[j]) {
            max_val = fmaxf(max_val, match_val);
            break;
        }
        match_val += gap_ext;
    }

    float insert_val = -gap_open - gap_ext * j;
    for (int jj = 0; jj < j; ++jj) {
        insert_val += gap_ext;
        max_val = fmaxf(max_val, insert_val);
    }

    float delete_val = -gap_open - gap_ext * i;
    for (int ii = 0; ii < i; ++ii) {
        delete_val += gap_ext;
        max_val = fmaxf(max_val, delete_val);
    }

    scores[i * len2 + j + 1] = max_val; // Out-of-bounds write
}
