// Calls the installed TRAC-IK library. No ROS node, driver, or motion publisher.
#include <trac_ik/trac_ik.hpp>
#include <kdl_parser/kdl_parser.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <urdf_parser/urdf_parser.h>
#include <memory>
#include <string>

struct Solver {
  KDL::Chain chain;
  int flange_segments = -1;
  std::unique_ptr<TRAC_IK::TRAC_IK> ik;
  std::unique_ptr<KDL::ChainFkSolverPos_recursive> fk;
};
extern "C" int piper_ik_abi() { return 1; }
extern "C" void* piper_create(const char* xml, const char* tip,
                               const double* lo, const double* hi, double timeout) {
  try {
    auto solver = std::make_unique<Solver>();
    KDL::Tree tree;
    auto model = urdf::parseURDF(xml);
    if (!model || !kdl_parser::treeFromUrdfModel(*model, tree) ||
        !tree.getChain("base_link", tip, solver->chain) || solver->chain.getNrOfJoints() != 6)
      return nullptr;
    int joint_index = 0;
    for (unsigned int i = 0; i < solver->chain.getNrOfSegments(); ++i) {
      const auto& segment = solver->chain.getSegment(i);
      if (segment.getName() == "link6") solver->flange_segments = i + 1;
      if (segment.getJoint().getType() != KDL::Joint::None &&
          segment.getJoint().getName() != "joint" + std::to_string(++joint_index)) return nullptr;
    }
    if (solver->flange_segments < 0) return nullptr;
    KDL::JntArray lower(6), upper(6);
    for (int i = 0; i < 6; ++i) { lower(i) = lo[i]; upper(i) = hi[i]; }
    solver->ik = std::make_unique<TRAC_IK::TRAC_IK>(solver->chain, lower, upper,
                                                 timeout, 1e-6, TRAC_IK::Distance);
    solver->fk = std::make_unique<KDL::ChainFkSolverPos_recursive>(solver->chain);
    return solver.release();
  } catch (...) { return nullptr; }
}
extern "C" void piper_destroy(void* handle) { delete static_cast<Solver*>(handle); }
extern "C" int piper_fk(void* handle, const double* q, double* p, double* r, int flange) {
  try {
    auto solver = static_cast<Solver*>(handle);
    KDL::JntArray joints(6);
    for (int i = 0; i < 6; ++i) joints(i) = q[i];
    KDL::Frame pose;
    int rc = solver->fk->JntToCart(joints, pose, flange ? solver->flange_segments : -1);
    if (rc < 0) return rc;
    for (int i = 0; i < 3; ++i) {
      p[i] = pose.p(i);
      for (int j = 0; j < 3; ++j) r[i * 3 + j] = pose.M(i, j);
    }
    return 0;
  } catch (...) { return -100; }
}
extern "C" int piper_ik(void* handle, const double* seed, const double* p, const double* r,
                        const double* lo, const double* hi, double* output) {
  try {
    auto solver = static_cast<Solver*>(handle);
    KDL::JntArray q(6), lower(6), upper(6), result(6);
    for (int i = 0; i < 6; ++i) { q(i) = seed[i]; lower(i) = lo[i]; upper(i) = hi[i]; }
    solver->ik->setKDLLimits(lower, upper);
    KDL::Frame pose(KDL::Rotation(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]),
                    KDL::Vector(p[0], p[1], p[2]));
    int rc = solver->ik->CartToJnt(q, pose, result);
    if (rc >= 0) for (int i = 0; i < 6; ++i) output[i] = result(i);
    return rc;
  } catch (...) { return -100; }
}
