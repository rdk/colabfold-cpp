// Standalone ASan/UBSan regression for signed 32-bit overflow guards in unindexFlaggedTokens().
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/unindex_overflow_test.cpp -o /tmp/unindex_overflow_test && /tmp/unindex_overflow_test
#include <atoms.h>
#include <cassert>
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

rfd4p::atoms::AtomArray makeAtoms(const std::vector<int>& resIds,
                                  const std::vector<int>& idxFlags,
                                  const std::vector<int>& idxGroups,
                                  const std::vector<int>& tokenIds = {}) {
  const size_t n = resIds.size();
  rfd4p::atoms::AtomArray a;
  a.site.n = n;
  a.site.chainId.assign(n, "A");
  a.site.resName.assign(n, "ALA");
  a.site.atomName.assign(n, "CA");
  a.site.element.assign(n, "C");
  a.site.labelAltId.assign(n, ".");
  a.site.insCode.assign(n, "");
  a.site.labelEntityId.assign(n, 1);
  a.site.resId = resIds;
  a.site.authSeqId.assign(n, 1);
  a.site.atomId.resize(n);
  a.site.charge.assign(n, 0);
  a.site.hetero.assign(n, 0);
  a.site.x.resize(n);
  a.site.y.assign(n, 0.0);
  a.site.z.assign(n, 0.0);
  a.site.occupancy.assign(n, 1.0);
  a.site.bFactor.assign(n, 20.0);
  a.site.atomicNumber.assign(n, 6);
  a.site.chainType.assign(n, rfd4p::tables::TT_PROTEIN);
  a.site.isPolymer.assign(n, 1);
  a.site.isAromatic.assign(n, 0);
  a.site.isLeavingAtom.assign(n, 0);
  a.site.chemCompType.assign(n, "L-PEPTIDE LINKING");
  for (size_t i = 0; i < n; ++i) {
    a.site.atomId[i] = (int)i + 1;
    a.site.x[i] = 3.8 * (double)i;
  }
  a.ids = rfd4p::cif::computeIds(a.site, a.bonds);
  if (tokenIds.empty()) {
    a.tokenId.resize(n);
    for (size_t i = 0; i < n; ++i) a.tokenId[i] = (int)i;
  } else {
    a.tokenId = tokenIds;
  }
  a.atomize.assign(n, 0);
  a.isCovalentModification.assign(n, 0);
  a.ann.ints["condition_index_1_residue"] = idxFlags;
  a.ann.ints["condition_index-group_1_token"] = idxGroups;
  return a;
}

template <typename Fn>
void expectThrows(Fn&& fn, const char* needle, const char* label) {
  bool ok = false;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    ok = std::string(e.what()).find(needle) != std::string::npos;
    if (!ok) fprintf(stderr, "%s: unexpected error: %s\n", label, e.what());
  }
  assert(ok);
}

}  // namespace

int main() {
  // Positive control: normal unindexing places unindexed copy after max resId + 1.
  {
    auto a = makeAtoms({1, 2, 3}, {1, 0, 1}, {0, 1, 0});
    rfd4p::atoms::unindexFlaggedTokens(a);
    assert(a.n() == 3);
    assert((a.site.resId == std::vector<int>{1, 3, 4}));
  }
  // Previously overflowed atoms.h:1529 (2000000001 - -2000000000), yet final resId 2000000001 fits in int32.
  {
    auto a = makeAtoms({-2000000000, 2000000000}, {0, 1}, {1, 0});
    rfd4p::atoms::unindexFlaggedTokens(a);
    assert((a.site.resId == std::vector<int>{1999999999, 2000000001}));
  }
  // Previously overflowed atoms.h:1614 (2000000000 - -2000000000) when flanking check ran.
  {
    auto a = makeAtoms({-2000000000, 0, 2000000000}, {1, 0, 1}, {0, 1, 0});
    rfd4p::atoms::unindexFlaggedTokens(a);
    assert((a.site.resId == std::vector<int>{-2000000000, 2000000000, 2000000001}));
  }
  // Previously overflowed atoms.h:1490 (INT32_MAX + 1) and now throws cleanly when shifted > INT32_MAX.
  expectThrows([] {
    auto a = makeAtoms({1, INT_MAX}, {0, 1}, {1, 0});
    rfd4p::atoms::unindexFlaggedTokens(a);
  }, "unindexed residue id exceeds 32-bit integer range", "resId INT32_MAX");
  // Token id overflow check at INT32_MAX.
  expectThrows([] {
    auto a = makeAtoms({1, 2}, {0, 1}, {1, 0}, {0, INT_MAX});
    rfd4p::atoms::unindexFlaggedTokens(a);
  }, "token id exceeds 32-bit integer range", "tokenId INT32_MAX");
  // Collapsed residue id underflow below INT32_MIN.
  expectThrows([] {
    auto a = makeAtoms({1, INT_MIN}, {0, 1}, {1, 0});
    rfd4p::atoms::unindexFlaggedTokens(a);
  }, "collapsed residue id exceeds 32-bit integer range", "collapse INT32_MIN");
  // Index group shift overflow (sawIdx=false, minUnidxGrp=INT32_MIN -> shift = 2147483648; wait: INT32_MIN + shift = 0 fits,
  // whereas sawIdx=true with maxIdxGrp=2000000000, minUnidxGrp=-2000000000, second unidx=2000000000 overflows).
  {
    auto a = makeAtoms({1, 2}, {0, 0}, {INT_MIN, INT_MIN});
    rfd4p::atoms::unindexFlaggedTokens(a);
    assert((a.ann.ints["condition_index-group_1_token"] == std::vector<int>{0, 0}));
  }
  expectThrows([] {
    auto a = makeAtoms({1, 2, 3}, {1, 0, 0}, {2000000000, -2000000000, 2000000000});
    rfd4p::atoms::unindexFlaggedTokens(a);
  }, "index group id exceeds 32-bit integer range", "index group overflow");
  puts("unindex_overflow_test: ok");
  return 0;
}
