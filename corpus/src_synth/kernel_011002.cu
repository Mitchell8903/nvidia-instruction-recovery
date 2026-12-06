// task: Price Bermudan swaption (double, Monte Carlo, multiple exercise dates)
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: seed for random number generator, paths: array of simulated stock paths, nPaths: number of paths, exerciseDates: array of exercise dates, payoff: payoff function pointer, result: output array for swaption price, dt: time step between paths
// bounds: nPaths > 0, len(exerciseDates) > 0, exerciseDates are sorted in ascending order, exerciseDates[0] >= 0
// launch: <launch contract>
extern "C" __global__ void kernel_entry(long long seed, double* paths, int nPaths, const double* exerciseDates, int nExercises, double (*payoff)(double), double dt, double* result) {
    __shared__ double shared_paths[256];
    long long path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id < nPaths) {
        shared_paths[threadIdx.x] = paths[path_id * nExercises];
    }
    __syncthreads();

    double price = 0.0;
    for (int i = 0; i < nExercises; ++i) {
        int exercise_index = path_id * nExercises + i;
        if (exercise_index >= nPaths * nExercises) break;
        double current_price = shared_paths[threadIdx.x];
        price = max(price, payoff(current_price));
    }

    __shared__ double sum;
    sum = 0.0;
    int stride = blockDim.x / warpSize;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            sum += shared_paths[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, price * dt);
    }
}
