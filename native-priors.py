"""Extend the pinned colmap-wasm wrapper using stock COLMAP APIs only."""
from pathlib import Path
src = Path('native/entry/web.cc')
s = src.read_text()
def replace(a,b):
    global s
    assert s.count(a)==1, a
    s=s.replace(a,b)
replace('double g_camera_params[3];','''double g_camera_params[4];
std::vector<PosePrior> dl_priors;''')
replace('g_image_ids.clear();','g_image_ids.clear(); dl_priors.clear(); g_camera_params[3] = 0;')
replace('EMSCRIPTEN_KEEPALIVE int cw_map_run(int seed) {', '''
// Call once after adding images. K=[f,cx,cy], rows=[camera center, down in CV].
EMSCRIPTEN_KEEPALIVE int dl_priors_set(const double* k, const double* rows,
                                      int count, double sigma) {
  return Guard([&] {
    if (!g_db || count < 3 || count != int(g_image_ids.size()) ||
        !dl_priors.empty() || !k || !rows || !(k[0]>0 && sigma>0)) return -1;
    Camera camera=Camera::CreateFromModelName(g_camera.camera_id, "SIMPLE_RADIAL",
                                              k[0],g_camera.width,g_camera.height);
    camera.params={k[0],k[1],k[2],0.0};
    camera.has_prior_focal_length=true;
    g_db->UpdateCamera(camera);
    g_camera=camera;
    for (int i=0;i<count;++i) {
      PosePrior prior;
      prior.corr_data_id=g_db->ReadImage(g_image_ids[i]).DataId();
      prior.coordinate_system=PosePrior::CoordinateSystem::CARTESIAN;
      prior.position=Eigen::Vector3d(rows[6*i],rows[6*i+1],rows[6*i+2]);
      prior.gravity=Eigen::Vector3d(rows[6*i+3],rows[6*i+4],rows[6*i+5]);
      if (!prior.position.allFinite() || !(prior.gravity.norm()>0.9)) return -1;
      prior.gravity.normalize();
      prior.position_covariance=sigma*sigma*Eigen::Matrix3d::Identity();
      prior.pose_prior_id=g_db->WritePosePrior(prior);
      dl_priors.push_back(prior);
    }
    return count;
  });
}
EMSCRIPTEN_KEEPALIVE int cw_map_run(int seed) {''')
replace('if (!CalibrateViewGraph(', 'if (dl_priors.empty() && !CalibrateViewGraph(')
replace('GlobalPipelineOptions options;', '''GlobalPipelineOptions options;
    if (!dl_priors.empty()) {
      options.mapper.rotation_averaging.use_gravity=true;
      auto& ba=options.mapper.bundle_adjustment;
      ba.refine_principal_point=false;
      ba.refine_focal_length=true;
      ba.refine_extra_params=true;
      ba.ceres->use_gpu=false;
    }''')
replace('const auto rec = manager->Get(0);','''const auto rec = manager->Get(0);
    if (!dl_priors.empty()) {
      BundleAdjustmentConfig config;
      for (const image_t id : rec->RegImageIds()) config.AddImage(id);
      auto ba=options.mapper.BundleAdjustment();
      // Only unlock the shared principal point in final pose-prior BA.
      ba.refine_principal_point=true;
      ba.ceres->solver_options.num_threads=1;
      ba.ceres->solver_options.max_num_iterations=50;
      ba.ceres->auto_select_solver_type=true;
      PosePriorBundleAdjustmentOptions prior;
      prior.alignment_ransac_options.random_seed=seed;
      auto solver=CreatePosePriorBundleAdjuster(ba,prior,config,dl_priors,*rec);
      if (!solver->Solve()->IsSolutionUsable()) return 0;
      rec->UpdatePoint3DErrors();
      g_camera_params[3]=rec->Cameras().begin()->second.params.at(3);
    }''')
replace('g_db.reset();','dl_priors.clear(); g_db.reset();')
src.write_text(s)
