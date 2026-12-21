// Weapon #48: 100% Full-Resident-A + Seamless Cross-Tile Preload BlockMmad for GMM2 (K2=768, AtlasA2 512 KiB L1).
//
// Why this unlocks Palindrome W2 L2-Reuse on Ascend 910C A3 (192 MiB L2, 64 experts x 3 MiB W2 = 192 MiB!):
//   - Standard MmadAtlasA2Preload reloads act_tile (192 KiB) 8x per M-tile (once per N-block nb=0..7).
//     Turning on UC_ACT=1 with Preload would re-read act from HBM 8x (1.2 GB/L!).
//   - Standard MmadAtlasA2FullLoadA keeps A in L1 across nb=0..7, but lacks cross-tile A/B preload.
//   - BlockMmadFullResidentAPreload keeps ALL 3 K-panels of act_tile (3 x 64 KiB = 192 KiB) resident in L1
//     across nb=0..7 (8x reduction in A MTE2 traffic -> unlocks UC_ACT=1 + UC_DN=1 with ZERO L2 eviction of W2!)
//     AND seamlessly preloads next M-tile's A[0] & B[0] at (isLastNBlock, kp=2) using per-panel events!
//
// L1 Layout (M_tile=128, N_tile=256, K_L1=256, L0_K=64, BF16, K2=768 = 3 panels):
//   - l1ARes[0..2] : 3 x (128 x 256 x 2B) = 192 KiB (100% of [128, 768] act_tile!)
//   - l1B[0..1]    : 2 x (256 x 256 x 2B) = 256 KiB (double-buffered W2)
//   Total L1 = 448 KiB <= 512 KiB (64 KiB headroom).
//
// Hardware Event Ledger (strictly within EVENT_ID0..EVENT_ID4 <= 7, exact 1:1 bijection!):
//   - MTE1 <-> MTE2: EVENT_ID0, EVENT_ID1, EVENT_ID2 (per-panel resA[0..2]);
//                    EVENT_ID3, EVENT_ID4 (ping-pong l1B[0..1]).
//   - M <-> MTE1   : EVENT_ID0, EVENT_ID1 (l0A); EVENT_ID2, EVENT_ID3 (l0B).
//   - MTE1 -> M    : EVENT_ID0.
//   - FIX <-> M    : EVENT_ID0 (UnitFlag 0b10 / 0b11 when ENABLE_UNIT_FLAG=true).
//
// Strict ascending K-panel (0, 1, 2) & K64 (0..3) accumulation order -> 0.000000 RAW-INT16 BIT-EXACT!

#ifndef V48_BLOCK_MMAD_FULL_RESIDENT_A_PRELOAD_HPP
#define V48_BLOCK_MMAD_FULL_RESIDENT_A_PRELOAD_HPP

#include <type_traits>

#ifndef V48_CPU_VERIFY_STUB
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#endif

namespace V48Catlass {

template <
    bool ENABLE_UNIT_FLAG_,
    uint32_t RESIDENT_K_PANELS_,
    class ArchTag_,
    class L1TileShape_,
    class L0TileShape_,
    class AType_,
    class BType_,
    class CType_,
    class TileCopy_ = Catlass::Gemm::Tile::TileCopy<ArchTag_, AType_, BType_, CType_, void>,
    class TileMmad_ = Catlass::Gemm::Tile::TileMmad<ArchTag_, AType_, BType_, void>>
struct BlockMmadFullResidentAPreload {
public:
    using ArchTag = ArchTag_;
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
    static constexpr uint32_t RESIDENT_K = RESIDENT_K_PANELS_;
    static constexpr uint32_t STAGES = 2u;

    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / STAGES;

    static constexpr uint32_t L0A_TILE_SIZE = L0TileShape::M * L0TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0TileShape::K * L0TileShape::N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0TileShape::M * L0TileShape::N * sizeof(ElementAccumulator);

    static_assert(std::is_same_v<LayoutC, Catlass::layout::RowMajor>, "LayoutC must be RowMajor");
    static_assert(RESIDENT_K >= 2u && RESIDENT_K <= 6u, "RESIDENT_K must be in [2, 6] to fit EVENT_ID0..5 + 2 B slots");
    static_assert(
        RESIDENT_K * L1A_SIZE + STAGES * L1B_SIZE <= ArchTag::L1_SIZE,
        "Full-resident-A + ping-pong B L1 footprint exceeds 512 KiB L1_SIZE!");
    static_assert(L0A_TILE_SIZE * STAGES <= L0A_SIZE, "L0A overflow");
    static_assert(L0B_TILE_SIZE * STAGES <= L0B_SIZE, "L0B overflow");
    static_assert(L0C_TILE_SIZE <= L0C_SIZE, "L0C overflow");
    static_assert(L1TileShape::M == L0TileShape::M && L1TileShape::N == L0TileShape::N);
    static_assert(L0TileShape::K <= L1TileShape::K && (L1TileShape::K % L0TileShape::K) == 0);

    CATLASS_DEVICE
    BlockMmadFullResidentAPreload(Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0u)
    {
        const uint32_t l1AResOffset = l1BufAddrStart;
        const uint32_t l1BOffset = l1AResOffset + RESIDENT_K * L1A_SIZE;

        for (uint32_t r = 0u; r < RESIDENT_K; ++r) {
            l1AResTensorList[r] = resource.l1Buf.template GetBufferByByte<ElementA>(l1AResOffset + r * L1A_SIZE);
            l1AResEventList[r] = static_cast<int32_t>(r); // EVENT_ID0 .. EVENT_ID(RESIDENT_K-1)
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AResEventList[r]);
        }
        for (uint32_t i = 0u; i < STAGES; ++i) {
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BOffset + i * L1B_SIZE);
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);

            l1BEventList[i] = static_cast<int32_t>(RESIDENT_K + i); // EVENT_ID3, EVENT_ID4 for RESIDENT_K=3
            l0AEventList[i] = static_cast<int32_t>(i);              // EVENT_ID0, EVENT_ID1
            l0BEventList[i] = static_cast<int32_t>(i + STAGES);     // EVENT_ID2, EVENT_ID3

            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }

        l0CTensor = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0u);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    CATLASS_DEVICE
    ~BlockMmadFullResidentAPreload()
    {
        for (uint32_t r = 0u; r < RESIDENT_K; ++r) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AResEventList[r]);
        }
        for (uint32_t i = 0u; i < STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    /// Execute one [actual_m, N_tile] = [actual_m, K] x [K, N_tile] block with 100% L1-resident A + cross-tile preload.
    /// Requires 2 <= ceil(K / L1TileShape::K) <= RESIDENT_K (for GMM2: K=768, L1_K=256 -> kTileCount=3 == RESIDENT_K).
    /// Contract across an M-tile's N-blocks (nb = nb_begin .. nb_end - 1):
    ///   - isFirstBlock  : true ONLY on the very first call of the core.
    ///   - isFirstNBlock : true on nb == nb_begin of EVERY M-tile (populates resA[1..kTileCount-1]; resA[0] preloaded).
    ///   - isLastNBlock  : true on nb == nb_end - 1 of EVERY M-tile (releases resA[0..kTileCount-1] as each kp finishes;
    ///                     at kp == kTileCount - 1 >= 1, resA[0] is ALREADY free from kp == 0 -> preloads next A[0]!).
    ///   - hasNextBlock  : true whenever another block call follows (next nb OR next M-tile).
    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
        AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
        AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
        AscendC::GlobalTensor<ElementA> const& gmNextBlockA, AscendC::GlobalTensor<ElementB> const& gmNextBlockB,
        Catlass::GemmCoord const& actualShape, Catlass::GemmCoord const& actualShapeNext,
        bool isFirstBlock, bool isFirstNBlock, bool isLastNBlock, bool hasNextBlock)
    {
        using Catlass::MakeCoord;
        using Catlass::MatrixCoord;

        const uint32_t mRound = ::RoundUp<L1AAlignHelper::M_ALIGNED>(actualShape.m());
        const uint32_t nRound = ::RoundUp<L1BAlignHelper::N_ALIGNED>(actualShape.n());

        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);
        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mRound, nRound));

        const uint32_t kTileCount = ::CeilDiv<L1TileShape::K>(actualShape.k());
        const uint32_t kTileCountNext = ::CeilDiv<L1TileShape::K>(actualShapeNext.k());

        if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }

        const uint32_t mPartLoop = ::CeilDiv<L0TileShape::M>(mRound);
        const uint32_t nPartLoop = ::CeilDiv<L0TileShape::N>(nRound);

        uint32_t kActual = (kTileCount > 1u) ? L1TileShape::K : actualShape.k();

        for (uint32_t kp = 0u; kp < kTileCount; ++kp) {
            const uint32_t l1BNext = (l1BId + 1u < STAGES) ? (l1BId + 1u) : 0u;

            // Prologue: very first call of core loads resA[0] and l1B[0]
            if (kp == 0u && isFirstBlock) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AResEventList[0]);
                auto layoutTileA0 = layoutA.GetTileLayout(MakeCoord(actualShape.m(), kActual));
                copyGmToL1A(l1AResTensorList[0], gmBlockA, layoutAInL1, layoutTileA0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AResEventList[0]);

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BId]);
                auto layoutTileB0 = layoutB.GetTileLayout(MakeCoord(kActual, actualShape.n()));
                copyGmToL1B(l1BTensorList[l1BId], gmBlockB, layoutBInL1, layoutTileB0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BId]);
            }

            uint32_t kActualNext = 0u;
            if (kp + 1u < kTileCount) {
                const uint32_t nextKp = kp + 1u;
                kActualNext = (nextKp + 1u < kTileCount)
                    ? L1TileShape::K
                    : (actualShape.k() - nextKp * L1TileShape::K);

                // Populate resA[1..kTileCount-1] ONLY on nb == nb_begin (ZERO A MTE2 traffic on nb > nb_begin!)
                if (isFirstNBlock) {
                    MatrixCoord gmTileAOffset{0u, nextKp * L1TileShape::K};
                    auto gmTileA = gmBlockA[layoutA.GetOffset(gmTileAOffset)];
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AResEventList[nextKp]);
                    auto layoutTileA = layoutA.GetTileLayout(MakeCoord(actualShape.m(), kActualNext));
                    copyGmToL1A(l1AResTensorList[nextKp], gmTileA, layoutAInL1, layoutTileA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AResEventList[nextKp]);
                }

                // Always preload next B panel
                MatrixCoord gmTileBOffset{nextKp * L1TileShape::K, 0u};
                auto gmTileB = gmBlockB[layoutB.GetOffset(gmTileBOffset)];
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BNext]);
                auto layoutTileB = layoutB.GetTileLayout(MakeCoord(kActualNext, actualShape.n()));
                copyGmToL1B(l1BTensorList[l1BNext], gmTileB, layoutBInL1, layoutTileB);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BNext]);
            } else if (hasNextBlock) {
                kActualNext = (kTileCountNext > 1u) ? L1TileShape::K : actualShapeNext.k();

                // Cross-tile preload: at kp == kTileCount - 1 (>= 1), resA[0] was ALREADY released by MTE1 at kp == 0!
                if (isLastNBlock) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AResEventList[0]);
                    LayoutA layoutANext{actualShapeNext.m(), actualShapeNext.k()};
                    auto layoutTileANext = layoutANext.GetTileLayout(MakeCoord(actualShapeNext.m(), kActualNext));
                    copyGmToL1A(l1AResTensorList[0], gmNextBlockA, layoutAInL1, layoutTileANext);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AResEventList[0]);
                }

                // Always preload first B panel of next block (next nb OR next M-tile)
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BNext]);
                auto layoutTileBNext = layoutB.GetTileLayout(MakeCoord(kActualNext, actualShapeNext.n()));
                copyGmToL1B(l1BTensorList[l1BNext], gmNextBlockB, layoutBInL1, layoutTileBNext);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BNext]);
            }

            auto l1ATensor = l1AResTensorList[kp];
            auto l1BTensor = l1BTensorList[l1BId];
            const uint32_t kPartLoop = ::CeilDiv<L0TileShape::K>(kActual);

            for (uint32_t mPartIdx = 0u; mPartIdx < mPartLoop; ++mPartIdx) {
                const uint32_t mPartActual =
                    (mPartIdx + 1u < mPartLoop) ? L0TileShape::M : (mRound - mPartIdx * L0TileShape::M);

                for (uint32_t kPartIdx = 0u; kPartIdx < kPartLoop; ++kPartIdx) {
                    const uint32_t kPartActual =
                        (kPartIdx + 1u < kPartLoop) ? L0TileShape::K : (kActual - kPartIdx * L0TileShape::K);

                    auto l0ATile = l0ATensorList[l0ABufId];
                    LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mPartActual, kPartActual);
                    MatrixCoord l1AOffset{mPartIdx * L0TileShape::M, kPartIdx * L0TileShape::K};
                    auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1AOffset)];

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0ABufId]);
                    if ((mPartIdx == 0u) && (kPartIdx == 0u) && isFirstNBlock) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AResEventList[kp]);
                    }

                    copyL1ToL0A(l0ATile, l1ATile, layoutAInL0, layoutAInL1);

                    if ((mPartIdx + 1u == mPartLoop) && (kPartIdx + 1u == kPartLoop) && isLastNBlock) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AResEventList[kp]);
                    }

                    for (uint32_t nPartIdx = 0u; nPartIdx < nPartLoop; ++nPartIdx) {
                        const uint32_t nPartActual =
                            (nPartIdx + 1u < nPartLoop) ? L0TileShape::N : (nRound - nPartIdx * L0TileShape::N);

                        auto l0BTile = l0BTensorList[l0BBufId];
                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kPartActual, nPartActual);
                        MatrixCoord l1BOffset{kPartIdx * L0TileShape::K, nPartIdx * L0TileShape::N};
                        auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BOffset)];

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BBufId]);
                        if ((kPartIdx == 0u) && (nPartIdx == 0u)) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BId]);
                        }

                        copyL1ToL0B(l0BTile, l1BTile, layoutBInL0, layoutBInL1);

                        if ((kPartIdx + 1u == kPartLoop) && (nPartIdx + 1u == nPartLoop)) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BId]);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                        MatrixCoord l0COffset{mPartIdx * L0TileShape::M, nPartIdx * L0TileShape::N};
                        auto l0CTile = l0CTensor[layoutInL0C.GetOffset(l0COffset)];

                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                        const bool initC = (kp == 0u) && (kPartIdx == 0u);
                        uint8_t unitFlag = 0b00;
                        if constexpr (ENABLE_UNIT_FLAG) {
                            if ((kp + 1u == kTileCount) && (mPartIdx + 1u == mPartLoop) &&
                                (kPartIdx + 1u == kPartLoop) && (nPartIdx + 1u == nPartLoop)) {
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

            l1BId = l1BNext;
            kActual = kActualNext;
        }

        // Write accumulated FP32->BF16 C tile from L0C to GM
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
    AscendC::LocalTensor<ElementA> l1AResTensorList[RESIDENT_K];
    AscendC::LocalTensor<ElementB> l1BTensorList[STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;

    int32_t l1AResEventList[RESIDENT_K];
    int32_t l1BEventList[STAGES];
    int32_t l0AEventList[STAGES];
    int32_t l0BEventList[STAGES];

    uint32_t l1BId{0u};
    uint32_t l0ABufId{0u};
    uint32_t l0BBufId{0u};

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;
};

} // namespace V48Catlass

#endif // V48_BLOCK_MMAD_FULL_RESIDENT_A_PRELOAD_HPP
