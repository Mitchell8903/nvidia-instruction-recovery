// task: Generate theoretical b-ion series masses for a peptide (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* masses, const char* sequence, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Ions are represented as a single character code in the sequence
    switch (sequence[idx]) {
        case 'A': masses[idx] = 71.0371; break;
        case 'C': masses[idx] = 103.0428; break;
        case 'D': masses[idx] = 115.0269; break;
        case 'E': masses[idx] = 129.0426; break;
        case 'F': masses[idx] = 147.0684; break;
        case 'G': masses[idx] = 57.0214; break;
        case 'H': masses[idx] = 137.0589; break;
        case 'I': masses[idx] = 113.0841; break;
        case 'K': masses[idx] = 128.0948; break;
        case 'L': masses[idx] = 113.0841; break;
        case 'M': masses[idx] = 131.0405; break;
        case 'N': masses[idx] = 114.0429; break;
        case 'P': masses[idx] = 97.0688; break;
        case 'Q': masses[idx] = 128.0586; break;
        case 'R': masses[idx] = 156.1012; break;
        case 'S': masses[idx] = 87.0320; break;
        case 'T': masses[idx] = 101.0476; break;
        case 'V': masses[idx] = 99.0684; break;
        case 'W': masses[idx] = 186.0793; break;
        case 'Y': masses[idx] = 163.0633; break;
        default: masses[idx] = 0.0f; break;
    }
}
