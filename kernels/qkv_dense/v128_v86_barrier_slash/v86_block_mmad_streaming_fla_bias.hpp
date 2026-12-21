#pragma once

// Weapon #86 (`v86_dense_full_res_a`): Streaming Full-Load-A + Resident Hardware-BT FP32 Bias
// supporting BOTH L1B_STAGES=2 (392 KiB L1, #45 ctrl) AND L1B_STAGES=3 (456 KiB L1, 3-stage B prefetch).
// Zero device lambdas; strict BalancedMTailPlan tile + next-tile resolution.

#include "v86_dense_desc.h"

#include <cstdint>
#include <type_traits>

#ifndef V86_CPU_VERIFY_STUB
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#endif

namespace v86_dense {

template <
    bool ENABLE_UNIT_FLAG_,
    uint32_t L1B_STAGES_,
    class AType_,
    class BType_,
    class CType_,
    class BiasType_,
    class TileCopy_ = Catlass::Gemm::Tile::TileCopy<Catlass::Arch::AtlasA2, AType_, BType_, CType_, BiasType_>,
    class TileMmad_ = Catlass::Gemm::Tile::TileMmad<Catlass::Arch::AtlasA2, AType_, BType_, BiasType_>>
struct BlockMmadStreamingFullLoadABiasV86 {
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementBias = typename BiasType_::Element;
    using LayoutBias = typename BiasType_::Layout;
    using ElementAccumulator =
        typename Catlass::Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;

    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy::CopyGmToL1B;
    using CopyGmToL1Bias = typename TileCopy::CopyGmToL1Bias;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using CopyL1ToBT = typename TileCopy::CopyL1ToBT;
    using CopyL0CToGm = typename TileCopy::CopyL0CToGm;

    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = Catlass::layout::zN;
    using L1AAlignHelper = Catlass::Gemm::helper::L1AlignHelper<ElementA, LayoutA>;

    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static constexpr uint32_t L0_STAGES = 2u;
    static constexpr uint32_t kTileM = 128u;
    static constexpr uint32_t kTileN = 256u;
    static constexpr uint32_t kChunkKA = 256u;
    static constexpr uint32_t kChunkKB = 128u;
    static constexpr uint32_t kL0K = 64u;
    static constexpr uint32_t kMaxKa = 4u;
    static constexpr uint32_t kMaxNCols = 2048u;

    static constexpr uint32_t L1A_CHUNK_BYTES = kTileM * kChunkKA * sizeof(ElementA);
    static constexpr uint32_t L1B_STAGE_BYTES = kChunkKB * kTileN * sizeof(ElementB);
    static constexpr uint32_t L1BIAS_BYTES = kMaxNCols * sizeof(ElementBias);
    static constexpr uint32_t TOTAL_L1_BYTES =
        kMaxKa * L1A_CHUNK_BYTES + L1B_STAGES * L1B_STAGE_BYTES + L1BIAS_BYTES;

    static constexpr uint32_t L0A_PINGPONG_BYTES = ArchTag::L0A_SIZE / L0_STAGES;
    static constexpr uint32_t L0B_PINGPONG_BYTES = ArchTag::L0B_SIZE / L0_STAGES;
    static constexpr uint32_t L0A_TILE_BYTES = kTileM * kL0K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_BYTES = kL0K * kTileN * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_BYTES = kTileM * kTileN * sizeof(ElementAccumulator);
    static constexpr uint32_t BT_TILE_BYTES = kTileN * sizeof(ElementAccumulator);

    static_assert(L1B_STAGES >= 2u && L1B_STAGES <= 3u);
    static_assert(TOTAL_L1_BYTES <= ArchTag::L1_SIZE);
    static_assert(L0A_TILE_BYTES * L0_STAGES <= ArchTag::L0A_SIZE);
    static_assert(L0B_TILE_BYTES * L0_STAGES <= ArchTag::L0B_SIZE);
    static_assert(L0C_TILE_BYTES <= ArchTag::L0C_SIZE);
    static_assert(BT_TILE_BYTES <= ArchTag::BIAS_SIZE);
    static_assert(L1B_STAGES + kMaxKa + 1u <= 8u);
    static_assert(std::is_same_v<ElementBias, float>);
    static_assert(std::is_same_v<LayoutC, Catlass::layout::RowMajor>);

    static constexpr int32_t kEvBiasLoad = 7;
    static constexpr int32_t kEvBT = 4;
    static constexpr int32_t kEvM = 0;
    static constexpr int32_t kEvFix = 0;

    CATLASS_DEVICE
    explicit BlockMmadStreamingFullLoadABiasV86(Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1Start = 0u)
    {
        uint32_t off = l1Start;
        for (uint32_t ka = 0u; ka < kMaxKa; ++ka) {
            l1ATensor_[ka] = resource.l1Buf.template GetBufferByByte<ElementA>(off + ka * L1A_CHUNK_BYTES);
            evA_[ka] = static_cast<int32_t>(L1B_STAGES + ka);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA_[ka]);
        }
        off += kMaxKa * L1A_CHUNK_BYTES;

        for (uint32_t s = 0u; s < L1B_STAGES; ++s) {
            l1BTensor_[s] = resource.l1Buf.template GetBufferByByte<ElementB>(off + s * L1B_STAGE_BYTES);
            evB_[s] = static_cast<int32_t>(s);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB_[s]);
        }
        off += L1B_STAGES * L1B_STAGE_BYTES;

        l1BiasTensor_ = resource.l1Buf.template GetBufferByByte<ElementBias>(off);
        l0BiasTensor_ = resource.btBuf.template GetBufferByByte<ElementAccumulator>(0u);

        for (uint32_t i = 0u; i < L0_STAGES; ++i) {
            l0ATensor_[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(i * L0A_PINGPONG_BYTES);
            l0BTensor_[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(i * L0B_PINGPONG_BYTES);
            evL0A_[i] = static_cast<int32_t>(i);
            evL0B_[i] = static_cast<int32_t>(i + L0_STAGES);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evL0A_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evL0B_[i]);
        }
        l0CTensor_ = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0u);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEvBT);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kEvFix);
    }

    CATLASS_DEVICE
    ~BlockMmadStreamingFullLoadABiasV86()
    {
        for (uint32_t ka = 0u; ka < kMaxKa; ++ka) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA_[ka]);
        }
        for (uint32_t s = 0u; s < L1B_STAGES; ++s) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evB_[s]);
        }
        for (uint32_t i = 0u; i < L0_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evL0A_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evL0B_[i]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEvBT);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kEvFix);
    }

    CATLASS_DEVICE
    void RunCore(
        AscendC::GlobalTensor<ElementA> const& gmA,
        AscendC::GlobalTensor<ElementB> const& gmB,
        LayoutB const& layoutB,
        AscendC::GlobalTensor<ElementBias> const& gmBias,
        AscendC::GlobalTensor<ElementC> const& gmC,
        BalancedMTailPlan const& plan,
        uint32_t n_cols,
        uint32_t k_dim,
        bool has_bias)
    {
        if (plan.local_tiles == 0u) {
            return;
        }
        const uint32_t m_rows = plan.m_rows;
        const uint32_t local_m_tiles = plan.local_tiles;
        const uint32_t n_blocks = n_cols / kTileN;
        const uint32_t num_ka = k_dim / kChunkKA;
        const uint32_t num_kb = k_dim / kChunkKB;

        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(kTileM, kChunkKA);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kChunkKB, kTileN);
        auto layoutBiasInL1 = Catlass::layout::VectorLayout(n_cols);
        auto layoutBiasInL0 = Catlass::layout::VectorLayout(kTileN);
        const LayoutC layoutC(m_rows, n_cols);

#define V86_START_LOAD_A(ka_idx, t_idx) \
        do { \
            uint32_t _row_base = 0u; \
            uint32_t _actual_m = 0u; \
            plan.GetTile((t_idx), _row_base, _actual_m); \
            const LayoutA _layoutA_tile{_actual_m, k_dim}; \
            auto _gmATile = gmA[static_cast<uint64_t>(_row_base) * k_dim + static_cast<uint64_t>(ka_idx) * kChunkKA]; \
            auto _tileShapeA = _layoutA_tile.GetTileLayout(Catlass::MakeCoord(_actual_m, kChunkKA)); \
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA_[ka_idx]); \
            copyGmToL1A_(l1ATensor_[ka_idx], _gmATile, layoutAInL1, _tileShapeA); \
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA_[ka_idx]); \
        } while (0)
#define V86_START_LOAD_B(b_slot, nb_idx, kb_idx) \
        do { \
            const uint32_t _k_off = (kb_idx) * kChunkKB; \
            const uint32_t _n_off = (nb_idx) * kTileN; \
            auto _gmBTile = gmB[static_cast<uint64_t>(layoutB.GetOffset(Catlass::MatrixCoord{_k_off, _n_off}))]; \
            auto _tileShapeB = layoutB.GetTileLayout(Catlass::MakeCoord(kChunkKB, kTileN)); \
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evB_[b_slot]); \
            copyGmToL1B_(l1BTensor_[b_slot], _gmBTile, layoutBInL1, _tileShapeB); \
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evB_[b_slot]); \
        } while (0)

        if (has_bias) {
            copyGmToL1Bias_(l1BiasTensor_, gmBias, layoutBiasInL1, layoutBiasInL1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kEvBiasLoad);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kEvBiasLoad);
        }

        V86_START_LOAD_A(0u, 0u);

        const uint32_t total_b_steps = local_m_tiles * n_blocks * num_kb;
        const uint32_t init_b = (total_b_steps < L1B_STAGES) ? total_b_steps : L1B_STAGES;
        for (uint32_t p = 0u; p < init_b; ++p) {
            const uint32_t p_nb = (p / num_kb) % n_blocks;
            const uint32_t p_kb = p % num_kb;
            V86_START_LOAD_B(p, p_nb, p_kb);
        }

        uint32_t b_step = 0u;
        uint32_t l0a_id = 0u;
        uint32_t l0b_id = 0u;

        for (uint32_t t = 0u; t < local_m_tiles; ++t) {
            uint32_t row_base = 0u;
            uint32_t actual_m = 0u;
            plan.GetTile(t, row_base, actual_m);
            const uint32_t mRound = ::RoundUp<L1AAlignHelper::M_ALIGNED>(actual_m);
            auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(Catlass::MakeCoord(mRound, kTileN));
            const bool has_next_t = (t + 1u < local_m_tiles);

            for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
                const uint32_t col = nb * kTileN;
                const bool is_first_nb = (nb == 0u);
                const bool is_last_nb = (nb + 1u == n_blocks);

                if constexpr (!ENABLE_UNIT_FLAG) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kEvFix);
                }

                for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                    const uint32_t ka = kb >> 1u;
                    const uint32_t kb_in_ka = kb & 1u;
                    const uint32_t b_slot = b_step % L1B_STAGES;

                    if (t == 0u && is_first_nb && kb_in_ka == 0u && (ka + 1u < num_ka)) {
                        V86_START_LOAD_A(ka + 1u, 0u);
                    }

                    if (is_first_nb && kb_in_ka == 0u) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA_[ka]);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB_[b_slot]);

                    for (uint32_t kPart = 0u; kPart < 2u; ++kPart) {
                        auto l0ATile = l0ATensor_[l0a_id];
                        auto l0BTile = l0BTensor_[l0b_id];
                        auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mRound, kL0K);
                        auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0K, kTileN);

                        const uint32_t l1a_k_off = kb_in_ka * kChunkKB + kPart * kL0K;
                        auto l1ATile = l1ATensor_[ka][layoutAInL1.GetOffset(Catlass::MatrixCoord{0u, l1a_k_off})];
                        auto l1BTile = l1BTensor_[b_slot][layoutBInL1.GetOffset(Catlass::MatrixCoord{kPart * kL0K, 0u})];

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evL0A_[l0a_id]);
                        copyL1ToL0A_(l0ATile, l1ATile, layoutAInL0, layoutAInL1);
                        const bool release_a = (is_last_nb && kb_in_ka == 1u && kPart == 1u);
                        if (release_a) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA_[ka]);
                        }

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evL0B_[l0b_id]);
                        copyL1ToL0B_(l0BTile, l1BTile, layoutBInL0, layoutBInL1);
                        if (kPart == 1u) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB_[b_slot]);
                            if (b_step + L1B_STAGES < total_b_steps) {
                                const uint32_t next_s = b_step + L1B_STAGES;
                                const uint32_t next_nb = (next_s / num_kb) % n_blocks;
                                const uint32_t next_kb = next_s % num_kb;
                                V86_START_LOAD_B(b_slot, next_nb, next_kb);
                            }
                        }
                        if (release_a && has_next_t) {
                            V86_START_LOAD_A(ka, t + 1u);
                        }

                        const bool initC = (kb == 0u && kPart == 0u);
                        if (initC && has_bias) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEvBT);
                            copyL1ToBT_(l0BiasTensor_, l1BiasTensor_[col], layoutBiasInL0, layoutBiasInL1);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kEvM);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kEvM);

                        uint8_t unitFlag = 0b00;
                        if constexpr (ENABLE_UNIT_FLAG) {
                            unitFlag = (kb + 1u == num_kb && kPart == 1u) ? 0b11 : 0b10;
                        }
                        if (initC && has_bias) {
                            tileMmad_(l0CTensor_, l0ATile, l0BTile, l0BiasTensor_, mRound, kTileN, kL0K, true, unitFlag);
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEvBT);
                        } else {
                            tileMmad_(l0CTensor_, l0ATile, l0BTile, mRound, kTileN, kL0K, initC, unitFlag);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evL0B_[l0b_id]);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evL0A_[l0a_id]);
                        l0b_id ^= 1u;
                        l0a_id ^= 1u;
                    }
                    ++b_step;
                }

                auto gmCTile = gmC[static_cast<uint64_t>(row_base) * n_cols + col];
                LayoutC layoutBlock = layoutC.GetTileLayout(Catlass::MakeCoord(actual_m, kTileN));
                if constexpr (!ENABLE_UNIT_FLAG) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kEvFix);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kEvFix);
                    copyL0CToGm_(gmCTile, l0CTensor_, layoutBlock, layoutInL0C);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kEvFix);
                } else {
                    copyL0CToGm_(gmCTile, l0CTensor_, layoutBlock, layoutInL0C, 0b11);
                }
            }
        }
#undef V86_START_LOAD_A
#undef V86_START_LOAD_B
    }

private:
    AscendC::LocalTensor<ElementA> l1ATensor_[kMaxKa];
    AscendC::LocalTensor<ElementB> l1BTensor_[L1B_STAGES];
    AscendC::LocalTensor<ElementBias> l1BiasTensor_;
    AscendC::LocalTensor<ElementA> l0ATensor_[L0_STAGES];
    AscendC::LocalTensor<ElementB> l0BTensor_[L0_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor_;
    AscendC::LocalTensor<ElementAccumulator> l0BiasTensor_;

    int32_t evA_[kMaxKa];
    int32_t evB_[L1B_STAGES];
    int32_t evL0A_[L0_STAGES];
    int32_t evL0B_[L0_STAGES];

    TileMmad tileMmad_;
    CopyGmToL1A copyGmToL1A_;
    CopyGmToL1B copyGmToL1B_;
    CopyGmToL1Bias copyGmToL1Bias_;
    CopyL1ToL0A copyL1ToL0A_;
    CopyL1ToL0B copyL1ToL0B_;
    CopyL1ToBT copyL1ToBT_;
    CopyL0CToGm copyL0CToGm_;
};

} // namespace v86_dense
