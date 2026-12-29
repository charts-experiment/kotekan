project(test_charts)

if(CUDAToolkit_FOUND)
    set(COMMON_TEST_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaBeamTrackerV5.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaDirectBeamTracker.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaAntennaMask.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaBiSLC.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaTransientTrigger.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaRfiMitigation.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaPirateBeamQuantize.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)

    set(COMMON_INCLUDE_DIRS
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/metadata
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/stages
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/dpdk
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib
        ${CMAKE_CURRENT_SOURCE_DIR}/../external/json
        ${CMAKE_CURRENT_SOURCE_DIR}/../external/fmt
        ${CMAKE_CURRENT_SOURCE_DIR}/../external/gputils/src_lib
        ${CMAKE_CURRENT_SOURCE_DIR}/../external/gputils/src_include)

    # 1. Benchmark Kotekan CUDA Tracker V5
    add_executable(benchmark_kotekan_cuda_tracker_v5 benchmark_kotekan_cuda_tracker_v5.cpp
                                                     ${COMMON_TEST_SRCS})
    target_link_libraries(benchmark_kotekan_cuda_tracker_v5 PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(benchmark_kotekan_cuda_tracker_v5 PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Benchmark Pipeline Stages
    add_executable(benchmark_pipeline_stages benchmark_pipeline_stages.cpp ${COMMON_TEST_SRCS})
    target_link_libraries(benchmark_pipeline_stages PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(benchmark_pipeline_stages PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Extensive Kotekan Beam Tracker Comprehensive Test Suite
    add_executable(test_beam_tracker_suite test_beam_tracker_suite.cpp ${COMMON_TEST_SRCS})
    target_link_libraries(test_beam_tracker_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_beam_tracker_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Chaos Engineering & Fault Injection Test Suite
    add_executable(test_chaos_engineering test_chaos_engineering.cpp ${COMMON_TEST_SRCS})
    target_link_libraries(test_chaos_engineering PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_chaos_engineering PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Benchmark Direct Beam Tracker (Zero Integration Window)
    add_executable(benchmark_direct_beam_tracker benchmark_direct_beam_tracker.cpp
                                                 ${COMMON_TEST_SRCS})
    target_link_libraries(benchmark_direct_beam_tracker PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(benchmark_direct_beam_tracker PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Head-to-Head Comparative Benchmark: Beam Tracker V5 vs. Direct Beam Tracker
    add_executable(benchmark_tracker_v5_vs_direct benchmark_tracker_v5_vs_direct.cpp
                                                  ${COMMON_TEST_SRCS})
    target_link_libraries(benchmark_tracker_v5_vs_direct PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(benchmark_tracker_v5_vs_direct PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Dead & Saturated Antenna Masking Stage Test Suite
    add_executable(test_antenna_masking_stage test_antenna_masking_stage.cpp ${COMMON_TEST_SRCS})
    target_link_libraries(test_antenna_masking_stage PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_antenna_masking_stage PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Big Master Pipeline Test: Masking Stage -> Direct Beam Tracker
    add_executable(benchmark_pipeline_masking_direct benchmark_pipeline_masking_direct.cpp
                                                     ${COMMON_TEST_SRCS})
    target_link_libraries(benchmark_pipeline_masking_direct PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(benchmark_pipeline_masking_direct PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. BiSLC (Joint Matrix Unmixing) Coherent Sidelobe Cancellation Suite
    add_executable(test_bislc_suite test_bislc_suite.cpp ${COMMON_TEST_SRCS})
    target_link_libraries(test_bislc_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_bislc_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Sub-frame Phase Interpolation Suite
    add_executable(test_phase_interpolation_suite test_phase_interpolation_suite.cpp
                                                  ${COMMON_TEST_SRCS})
    target_link_libraries(test_phase_interpolation_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_phase_interpolation_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Transient Trigger Comprehensive Test Suite (SK + Cross-Correlation + Ring Buffer Dump)
    add_executable(test_transient_trigger_suite test_transient_trigger_suite.cpp
                                                ${COMMON_TEST_SRCS})
    target_link_libraries(test_transient_trigger_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_transient_trigger_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Chained GPU Pipeline Verification Suite: Masking -> Direct Tracker -> MVDR / BiSLC
    add_executable(test_chained_mask_tracker_mvdr_suite test_chained_mask_tracker_mvdr_suite.cpp
                                                        ${COMMON_TEST_SRCS}
                                                        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsMvdr.cpp)
    target_link_libraries(test_chained_mask_tracker_mvdr_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_chained_mask_tracker_mvdr_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Dynamic Gains Loader & Calibration Math Unit Test Suite
    add_executable(test_phase1_gains_loader test_phase1_gains_loader.cpp
                                            ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsMvdr.cpp
                                            ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
                                            ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_phase1_gains_loader PRIVATE Threads::Threads)
    target_include_directories(test_phase1_gains_loader PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Lightweight GPU RFI Mitigation Stage Test & Benchmark Suite
    add_executable(test_rfi_mitigation_stage test_rfi_mitigation_stage.cpp ${COMMON_TEST_SRCS})
    target_link_libraries(test_rfi_mitigation_stage PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_rfi_mitigation_stage PRIVATE ${COMMON_INCLUDE_DIRS})

    # 1. Pirate FRB Beam Quantizer Test Suite
    add_executable(test_pirate_beam_quantize_suite test_pirate_beam_quantize_suite.cpp
                                                   ${COMMON_TEST_SRCS})
    target_link_libraries(test_pirate_beam_quantize_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_pirate_beam_quantize_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 11. Wave 3A Blackwell MMA & 2D FFT GPU Scaling Test Suite
    add_executable(test_wave3_gpu_scaling_suite test_wave3_gpu_scaling_suite.cpp
                                                ${COMMON_TEST_SRCS})
    target_link_libraries(test_wave3_gpu_scaling_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_wave3_gpu_scaling_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 12. Wave 3B Beam Upchannelizer Test Suite
    add_executable(
        test_beam_upchannelize_suite
        test_beam_upchannelize_suite.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaBeamUpchannelize.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_beam_upchannelize_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_beam_upchannelize_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 13. Wave 4A Multi-Beam Sub-Frame Coincidence & Transient Trigger Test Suite
    add_executable(
        test_transient_trigger_multibeam_suite
        test_transient_trigger_multibeam_suite.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaTransientTrigger.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_transient_trigger_multibeam_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_transient_trigger_multibeam_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 14. Fast/Slow KLT + Protected Subspace + Literature RFI + Direct Tracker FP16/WMMA Suite
    add_executable(
        test_fast_slow_klt_suite
        test_fast_slow_klt_suite.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaDirectBeamTracker.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaRfiMitigation.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsKltSpatialFilter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsFastSlowBridge.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsMvdr.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_fast_slow_klt_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_fast_slow_klt_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 15. Stage 7 Traceability Metadata & Host/GPU Weight Norm Parity Suite
    add_executable(
        test_stage7_traceability_suite
        test_stage7_traceability_suite.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaDirectBeamTracker.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsFastSlowBridge.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_stage7_traceability_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_stage7_traceability_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 16. Direct Beam Tracker Sign Convention & Format-2 Gains Suite
    add_executable(
        test_tracker_sign_convention
        test_tracker_sign_convention.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaDirectBeamTracker.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/utils/chartsMvdr.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_tracker_sign_convention PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_tracker_sign_convention PRIVATE ${COMMON_INCLUDE_DIRS})

    # 17. Multi-Beam 256-Ant WMMA, Filterbank, Multi-Format Veto Trigger & Dispersed Sweep Suite
    add_executable(test_multibeam_256ant_transient_suite test_multibeam_256ant_transient_suite.cpp)
    target_link_libraries(test_multibeam_256ant_transient_suite PRIVATE kotekan_cuda CUDA::cudart
                                                                        Threads::Threads)
    target_include_directories(test_multibeam_256ant_transient_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 18. Closed-Loop Tier-2 -> Tier-1 Real-Time Fine-Channel Baseband Trigger Suite
    add_executable(
        test_closed_loop_baseband_trigger_suite
        test_closed_loop_baseband_trigger_suite.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaBeamUpchannelize.cu)
    target_link_libraries(test_closed_loop_baseband_trigger_suite
                          PRIVATE kotekan_stages kotekan_core -Wl,--whole-archive kotekan_metadata
                                  -Wl,--no-whole-archive kotekan_utils CUDA::cudart
                                  Threads::Threads)
    target_include_directories(test_closed_loop_baseband_trigger_suite PRIVATE ${COMMON_INCLUDE_DIRS})

    # 19. CHARTS Prometheus Kernel Metrics Exposition, NaN Semantics & Timestamp Freshness Suite
    add_executable(test_charts_prometheus_metrics test_charts_prometheus_metrics.cpp)
    target_link_libraries(test_charts_prometheus_metrics PRIVATE kotekan_core CUDA::cudart
                                                                 Threads::Threads)
    target_include_directories(test_charts_prometheus_metrics PRIVATE ${COMMON_INCLUDE_DIRS})

    # 20. Fused RTX 5090 GPU 2-Tier Rolling Ring + 2-Stage Sub-Band FDMT Trigger Suite & Benchmark
    add_executable(
        test_gpu_fdmt_trigger_suite
        test_gpu_fdmt_trigger_suite.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/cuda/cudaFineFdmtTrigger.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/kotekanLogging.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../lib/core/errors.c)
    target_link_libraries(test_gpu_fdmt_trigger_suite PRIVATE CUDA::cudart Threads::Threads)
    target_include_directories(test_gpu_fdmt_trigger_suite PRIVATE ${COMMON_INCLUDE_DIRS})
endif()
