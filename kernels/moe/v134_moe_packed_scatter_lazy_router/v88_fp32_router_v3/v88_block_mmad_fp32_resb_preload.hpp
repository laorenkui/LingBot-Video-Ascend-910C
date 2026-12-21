#pragma once

// Weapon #88-Router: CATLASS-compatible FP32 Resident-B + Seamless Cross-Tile L1A Preload + Early PIPE_MTE2 kInDone!
//
// L1 Map (512 KiB exact on AtlasA2 / Ascend 910C A3):
//   - K_L1 =  64, R_B = 12: 2x32 KiB L1A + 2x32 KiB L1B_stream + 12x32 KiB L1B_res = 512 KiB (-37.5% w_gm MTE2!)
//   - K_L1 = 128, R_B =  4: 2x64 KiB L1A + 2x64 KiB L1B_stream +  4x64 KiB L1B_res = 512 KiB (-25.0% w_gm MTE2!)

#ifndef V88_CPU_SIM
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#endif

#include <cstdint>
#include <type_traits>

namespace v88_rtr {

template <
    bool ENABLE_UNIT_FLAG_,
    uint32_t R_B_SLABS_,
    class L1TileShape_,
    class L0TileShape_,
    class AType_,
    class BType_,
    class CType_,
    class TileCopy_ = Catlass::Gemm::Tile::TileCopy<Catlass::Arch::AtlasA2, AType_, BType_, CType_, void>,
    class TileMmad_ = Catlass::Gemm::Tile::TileMmad<Catlass::Arch::AtlasA2, AType_, BType_, void>>
struct BlockMmadFp32ResBPreload {
public:
    using ArchTag = Catlass::Arch::AtlasA2;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;
    using ElementAccumulator =
        typename Catlass::Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = Catlass::layout::zN;

    using L1AAlignHelper = Catlass::Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Catlass::Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr uint32_t R_B_SLABS = R_B_SLABS_;
    static constexpr uint32_t STAGES = 2u;
    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = ArchTag::L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = ArchTag::L0B_SIZE / STAGES;

    static_assert(std::is_same_v<LayoutC, Catlass::layout::RowMajor>, "LayoutC must be RowMajor");
    static_assert(R_B_SLABS >= 1u, "R_B_SLABS must be >= 1");
    static_assert(L1A_SIZE * STAGES + L1B_SIZE * (STAGES + R_B_SLABS) <= ArchTag::L1_SIZE, "L1 overflow");
    static_assert(L1TileShape::M == L0TileShape::M && L1TileShape::N == L0TileShape::N, "L1/L0 MN must match");
    static_assert(L0TileShape::K <= L1TileShape::K, "L0 K exceeds L1 K");

    CATLASS_DEVICE
    BlockMmadFp32ResBPreload(Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0u)
    {
        const uint32_t l1AOffset = l1BufAddrStart;
        const uint32_t l1BStreamOffset = l1AOffset + L1A_SIZE * STAGES;
        const uint32_t l1BResOffset = l1BStreamOffset + L1B_SIZE * STAGES;

        for (uint32_t i = 0u; i < STAGES; ++i) {
            l1ATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementA>(l1AOffset + L1A_SIZE * i);
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BStreamOffset + L1B_SIZE * i);
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);

            l1AEventList[i] = static_cast<int32_t>(i);
            l1BEventList[i] = static_cast<int32_t>(i + STAGES);
            l0AEventList[i] = static_cast<int32_t>(i);
            l0BEventList[i] = static_cast<int32_t>(i + STAGES);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t r = 0u; r < R_B_SLABS; ++r) {
            l1BResTensorList[r] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BResOffset + L1B_SIZE * r);
        }
        l0CTensor = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0u);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    CATLASS_DEVICE
    ~BlockMmadFp32ResBPreload()
    {
        for (uint32_t i = 0u; i < STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    // Load k = 0 .. R_B_SLABS-1 ONCE per AIC core into permanent L1B residency!
    CATLASS_DEVICE
    void PreloadResidentB(AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB, uint32_t nActual)
    {
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);
        auto layoutTileB = layoutB.GetTileLayout(Catlass::MakeCoord(L1TileShape::K, nActual));
        for (uint32_t r = 0u; r < R_B_SLABS; ++r) {
            Catlass::MatrixCoord gmOff{r * L1TileShape::K, 0u};
            auto gmTileB = gmBlockB[layoutB.GetOffset(gmOff)];
            copyGmToL1B(l1BResTensorList[r], gmTileB, layoutBInL1, layoutTileB);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
    }

    CATLASS_DEVICE
    void RunTile(
        AscendC::GlobalTensor<ElementA> const& gmBlockA,
        LayoutA const& layoutA,
        AscendC::GlobalTensor<ElementB> const& gmBlockB,
        LayoutB const& layoutB,
        AscendC::GlobalTensor<ElementC> const& gmBlockC,
        LayoutC const& layoutC,
        AscendC::GlobalTensor<ElementA> const& gmNextBlockA,
        LayoutA const& layoutNextA,
        Catlass::GemmCoord const& actualShape,
        Catlass::GemmCoord const& actualShapeNext,
        bool isFirstBlock,
        bool hasNextBlock,
        uint16_t kInReadyFlagBase,
        uint16_t kInDoneFlagBase,
        uint16_t curInSlot,
        uint16_t nextInSlot,
        bool releaseCurInDone)
    {
        const uint32_t mRound = ::RoundUp<L1AAlignHelper::M_ALIGNED>(actualShape.m());
        const uint32_t nRound = ::RoundUp<L1BAlignHelper::N_ALIGNED>(actualShape.n());

        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);
        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(Catlass::MakeCoord(mRound, nRound));

        const uint32_t kTileCount = ::CeilDiv<L1TileShape::K>(actualShape.k());
        const uint32_t mPartLoop = ::CeilDiv<L0TileShape::M>(mRound);
        const uint32_t nPartLoop = ::CeilDiv<L0TileShape::N>(nRound);

        if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }

        uint32_t kActual = (kTileCount > 1u) ? L1TileShape::K : actualShape.k();

        for (uint32_t kLoopIdx = 0u; kLoopIdx < kTileCount; ++kLoopIdx) {
            if (kLoopIdx == 0u && isFirstBlock) {
                Catlass::MatrixCoord gmAOff{0u, 0u};
                auto gmTileA = gmBlockA[layoutA.GetOffset(gmAOff)];
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                auto layoutTileA = layoutA.GetTileLayout(Catlass::MakeCoord(actualShape.m(), kActual));
                copyGmToL1A(l1ATensorList[l1AListId], gmTileA, layoutAInL1, layoutTileA);
                if (kTileCount == 1u && releaseCurInDone) {
                    AscendC::CrossCoreSetFlag<2u, PIPE_MTE2>(kInDoneFlagBase + curInSlot);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            }

            const uint32_t l1AListIdNext = (l1AListId + 1u < STAGES) ? (l1AListId + 1u) : 0u;
            uint32_t kActualNext = 0u;

            if (kLoopIdx + 1u < kTileCount) {
                const uint32_t kNext = kLoopIdx + 1u;
                kActualNext = (kNext + 1u < kTileCount) ? L1TileShape::K : (actualShape.k() - kNext * L1TileShape::K);

                // Prefetch next A slab from in_ring[curInSlot]
                Catlass::MatrixCoord gmAOff{0u, kNext * L1TileShape::K};
                auto gmTileA = gmBlockA[layoutA.GetOffset(gmAOff)];
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListIdNext]);
                auto layoutTileA = layoutA.GetTileLayout(Catlass::MakeCoord(actualShape.m(), kActualNext));
                copyGmToL1A(l1ATensorList[l1AListIdNext], gmTileA, layoutAInL1, layoutTileA);
                if (kNext + 1u == kTileCount && releaseCurInDone) {
                    // EARLY PIPE_MTE2 release of in_ring[curInSlot] before final Mmad + Fixpipe!
                    AscendC::CrossCoreSetFlag<2u, PIPE_MTE2>(kInDoneFlagBase + curInSlot);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdNext]);

                // Prefetch next B slab ONLY if beyond resident L1B range!
                if (kNext >= R_B_SLABS) {
                    const uint32_t bStageNext = (kNext - R_B_SLABS) & 1u;
                    Catlass::MatrixCoord gmBOff{kNext * L1TileShape::K, 0u};
                    auto gmTileB = gmBlockB[layoutB.GetOffset(gmBOff)];
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[bStageNext]);
                    auto layoutTileB = layoutB.GetTileLayout(Catlass::MakeCoord(kActualNext, actualShape.n()));
                    copyGmToL1B(l1BTensorList[bStageNext], gmTileB, layoutBInL1, layoutTileB);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[bStageNext]);
                }
            } else if (hasNextBlock) {
                // Seamless cross-tile k=0 L1A prefetch overlapped behind final Mmad + Fixpipe!
                // (k=0 B is already resident in l1BResTensorList[0] -> ZERO inter-tile B load!)
                const uint32_t kTileCountNext = ::CeilDiv<L1TileShape::K>(actualShapeNext.k());
                const uint32_t k0Next = (kTileCountNext > 1u) ? L1TileShape::K : actualShapeNext.k();
                AscendC::CrossCoreWaitFlag(kInReadyFlagBase + nextInSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListIdNext]);
                auto layoutTileANext = layoutNextA.GetTileLayout(Catlass::MakeCoord(actualShapeNext.m(), k0Next));
                copyGmToL1A(l1ATensorList[l1AListIdNext], gmNextBlockA, layoutAInL1, layoutTileANext);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdNext]);
            }

            const bool isResB = (kLoopIdx < R_B_SLABS);
            const uint32_t bStageCur = isResB ? 0u : ((kLoopIdx - R_B_SLABS) & 1u);
            auto l1ATensor = l1ATensorList[l1AListId];
            auto l1BTensor = isResB ? l1BResTensorList[kLoopIdx] : l1BTensorList[bStageCur];

            const uint32_t kPartLoop = ::CeilDiv<L0TileShape::K>(kActual);
            uint32_t l0ABufId = 0u;
            uint32_t l0BBufId = 0u;

            for (uint32_t mPartIdx = 0u; mPartIdx < mPartLoop; ++mPartIdx) {
                const uint32_t mPartActual =
                    (mPartIdx + 1u < mPartLoop) ? L0TileShape::M : (mRound - mPartIdx * L0TileShape::M);

                for (uint32_t kPartIdx = 0u; kPartIdx < kPartLoop; ++kPartIdx) {
                    const uint32_t kPartActual =
                        (kPartIdx + 1u < kPartLoop) ? L0TileShape::K : (kActual - kPartIdx * L0TileShape::K);

                    auto l0ATile = l0ATensorList[l0ABufId];
                    LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mPartActual, kPartActual);
                    Catlass::MatrixCoord l1AOffset{mPartIdx * L0TileShape::M, kPartIdx * L0TileShape::K};
                    auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1AOffset)];

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0ABufId]);
                    if (mPartIdx == 0u && kPartIdx == 0u) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
                    }
                    copyL1ToL0A(l0ATile, l1ATile, layoutAInL0, layoutAInL1);
                    if (mPartIdx + 1u == mPartLoop && kPartIdx + 1u == kPartLoop) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                    }

                    for (uint32_t nPartIdx = 0u; nPartIdx < nPartLoop; ++nPartIdx) {
                        const uint32_t nPartActual =
                            (nPartIdx + 1u < nPartLoop) ? L0TileShape::N : (nRound - nPartIdx * L0TileShape::N);

                        auto l0BTile = l0BTensorList[l0BBufId];
                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kPartActual, nPartActual);
                        Catlass::MatrixCoord l1BOffset{kPartIdx * L0TileShape::K, nPartIdx * L0TileShape::N};
                        auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BOffset)];

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BBufId]);
                        if (!isResB && kPartIdx == 0u && nPartIdx == 0u) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[bStageCur]);
                        }
                        copyL1ToL0B(l0BTile, l1BTile, layoutBInL0, layoutBInL1);
                        if (!isResB && kPartIdx + 1u == kPartLoop && nPartIdx + 1u == nPartLoop) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[bStageCur]);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        Catlass::MatrixCoord l0COffset{mPartIdx * L0TileShape::M, nPartIdx * L0TileShape::N};
                        auto l0CTile = l0CTensor[layoutInL0C.GetOffset(l0COffset)];
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                        const bool initC = (kLoopIdx == 0u && kPartIdx == 0u);
                        uint8_t unitFlag = 0b00;
                        if constexpr (ENABLE_UNIT_FLAG) {
                            if (kLoopIdx + 1u == kTileCount && mPartIdx + 1u == mPartLoop &&
                                kPartIdx + 1u == kPartLoop && nPartIdx + 1u == nPartLoop) {
                                unitFlag = 0b11;
                            } else {
                                unitFlag = 0b10;
                            }
                        }
                        tileMmad(l0CTile, l0ATile, l0BTile, mPartActual, nPartActual, kPartActual, initC, unitFlag);

                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BBufId]);
                        l0BBufId = (l0BBufId + 1u < STAGES) ? (l0BBufId + 1u) : 0u;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0ABufId]);
                    l0ABufId = (l0ABufId + 1u < STAGES) ? (l0ABufId + 1u) : 0u;
                }
            }

            l1AListId = l1AListIdNext;
            kActual = kActualNext;
        }

        LayoutC layoutBlock = layoutC.GetTileLayout(actualShape.GetCoordMN());
        if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            copyL0CToGm(gmBlockC, l0CTensor, layoutBlock, layoutInL0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        } else {
            copyL0CToGm(gmBlockC, l0CTensor, layoutBlock, layoutInL0C, 0b11);
        }
    }

protected:
    AscendC::LocalTensor<ElementA> l1ATensorList[STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList[STAGES];
    AscendC::LocalTensor<ElementB> l1BResTensorList[R_B_SLABS];
    AscendC::LocalTensor<ElementA> l0ATensorList[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;

    int32_t l1AEventList[STAGES];
    int32_t l1BEventList[STAGES];
    int32_t l0AEventList[STAGES];
    int32_t l0BEventList[STAGES];

    uint32_t l1AListId{0u};

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;
};

} // namespace v88_rtr
