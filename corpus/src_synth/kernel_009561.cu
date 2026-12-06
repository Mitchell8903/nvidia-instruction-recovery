// task: Merge overlapping m/z peaks within a defined tolerance (float, iterative merging)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mzs: float array of m/z values, intensities: float array of intensity values, num_peaks: int number of peaks, tol: float merge tolerance
// bounds: 0 <= i < num_peaks for all accesses to mzs and intensities
// launch: 1 block with grid size equal to or greater than num_peaks

__device__ void mergePeaks(float* mzs, float* intensities, int num_peaks, float tol) {
    __shared__ float shared_mz[256];
    __shared__ float shared_intensity[256];
    
    int tid = threadIdx.x;
    if (tid < num_peaks) {
        shared_mz[tid] = mzs[tid];
        shared_intensity[tid] = intensities[tid];
    }
    __syncthreads();

    for (int stride = 1; stride <= num_peaks / 2; stride *= 2) {
        int index = 2 * tid * stride;
        if (index + stride < num_peaks && fabs(shared_mz[index] - shared_mz[index + stride]) < tol) {
            shared_intensity[index] += shared_intensity[index + stride];
        }
    }

    __syncthreads();
    
    if (tid < num_peaks) {
        mzs[tid] = shared_mz[tid];
        intensities[tid] = shared_intensity[tid];
    }
}

extern "C" __global__ void kernel_entry(float* mzs, float* intensities, int num_peaks, float tol) {
    mergePeaks(mzs, intensities, num_peaks, tol);
}
