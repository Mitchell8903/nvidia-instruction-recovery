// task: Apply camera parameter increment (double, quaternion exponential map).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   params - double array of camera parameters [pos_x, pos_y, pos_z, qx, qy, qz, qw]
// bounds: params is a pointer to at least 7 elements
// launch: kernel should be launched with at least one block and one thread
extern "C" __global__ void kernel_entry(double *params) {
    int tid = threadIdx.x;
    if (tid < 7) {
        double pos_x = params[0];
        double pos_y = params[1];
        double pos_z = params[2];

        // Increment parameters
        params[0] = pos_x + 1.0;

        double qx = params[3];
        double qy = params[4];
        double qz = params[5];
        double qw = params[6];

        params[1] = pos_y + 1.0;
        params[2] = pos_z + 1.0;
        params[3] = qx * 2.0;
        params[4] = qy * 2.0;
        params[5] = qz * 2.0;
        params[6] = qw * 2.0;
    }
}
