// task: Perform PSO update for particles with adaptive inertia weight.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions[N][D], velocities[N][D], personalBests[N][D], globalBest[D], personalBestScores[N], globalBestScore, inertiaWeight, cognitiveWeight, socialWeight
// bounds: N > 0, D > 0, positions[i][j] in [-1.0, 1.0], velocities[i][j] in [-1.0, 1.0], personalBests[i][j] in [-1.0, 1.0], globalBest[j] in [-1.0, 1.0]
// launch: N * D / blockDim.x blocks per grid

extern "C" __global__ void kernel_entry(
    float* positions,
    float* velocities,
    float* personalBests,
    const float* globalBest,
    float* personalBestScores,
    float globalBestScore,
    float inertiaWeight,
    float cognitiveWeight,
    float socialWeight) {
    
    const int N = gridDim.x * blockDim.x;
    const int D = blockDim.y;

    const int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIdx >= N) return;

    for (int dim = threadIdx.y; dim < D; dim += blockDim.y) {
        float position = positions[particleIdx * D + dim];
        float velocity = velocities[particleIdx * D + dim];
        float personalBest = personalBests[particleIdx * D + dim];
        float personalBestScoreValue = personalBestScores[particleIdx];

        // Cognitive component
        float cognitiveTerm = cognitiveWeight * (personalBest - position);
        
        // Social component
        float socialTerm = socialWeight * ((globalBest[dim] - position) / globalBestScore);

        // Update velocity
        velocity = inertiaWeight * velocity + cognitiveTerm + socialTerm;

        // Bounds check and clamp velocity
        if (velocity < -1.0f) velocity = -1.0f;
        else if (velocity > 1.0f) velocity = 1.0f;

        // Update position
        position += velocity;

        // Bounds check and clamp position
        if (position < -1.0f) position = -1.0f;
        else if (position > 1.0f) position = 1.0f;

        // Write back updated values
        positions[particleIdx * D + dim] = position; // Original line
        velocities[particleIdx * D + dim + 1] = velocity; // Out-of-bounds write
    }
}
