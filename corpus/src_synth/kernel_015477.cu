// task: Interpolate `double` vertical profiles of ozone to new pressure levels using linear interpolation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   old_pres (input array of double, size n_old), old_ozone (input array of double, size n_old), new_pres (input array of double, size n_new)
// bounds: 0 <= i < n_old, 0 <= j < n_new
// launch: n_new blocks of 1 thread each

extern "C" __global__ void kernel_entry(const double* old_pres, const double* old_ozone, const double* new_pres, double* new_ozone, int n_old, int n_new) {
    long long j = blockIdx.x;
    if (j >= n_new) return;

    double target_press = new_pres[j];
    bool found = false;
    for (int i = 0; i < n_old - 1 && !found; ++i) {
        if (target_press >= old_pres[i] && target_press <= old_pres[i + 1]) {
            double ratio = (target_press - old_pres[i]) / (old_pres[i + 1] - old_pres[i]);
            new_ozone[j] = old_ozone[i] * (1.0 - ratio) + old_ozone[i + 1] * ratio; // Removed __syncthreads() here
            found = true;
        }
    }

    if (!found) {
        new_ozone[j] = 0.0; // If target pressure is outside the range, set ozone to 0
    }
}
