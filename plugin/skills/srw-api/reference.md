# SRW (srwpy) Public Python API Index

Derived from SRW `4.2.1` (`ochubar/SRW` @ `3c38a0d`). Refs are relative to
`env/python/srwpy/`. `srwl` is the compiled extension imported in `srwlib.py:8,13`.

---

## 1. Electron beam & particles

- `SRWLParticle(_x=0,_y=0,_z=0,_xp=0,_yp=0,_gamma=1,_relE0=1,_nq=-1)` — particle state. [srwlib.py:68]
  - `drift(_dist)` [srwlib.py:91]; `get_E(_unit='GeV')` [srwlib.py:100]
- `SRWLPartBeam(_Iavg=0,_nPart=0,_partStatMom1=None,_arStatMom2=None)` [srwlib.py:110]
  - `from_Twiss(_Iavg=0,_e=0,_sig_e=0,_emit_x=0,_beta_x=0,_alpha_x=0,_eta_x=0,_eta_x_pr=0,_emit_y=0,_beta_y=0,_alpha_y=0,_eta_y=0,_eta_y_pr=0)` [srwlib.py:146]
  - `from_RMS(_Iavg=0,_e=0,_sig_e=0,_sig_x=0,_sig_x_pr=0,_m_xx_pr=0,_sig_y=0,_sig_y_pr=0,_m_yy_pr=0)` [srwlib.py:173]; `drift(_dist)` [srwlib.py:196]
- `SRWLPrtTrj(...)` [srwlib.py:625] — `.allocate(_np,_allB=False)` [669], `.save_ascii(_file_path)` [683]
- `SRWLKickM(...)` [srwlib.py:713]
- C-bound: `srwl.CalcPartTraj(_prtTrj,_inMagFldC,_inPrec)` [srwlib.py:12104]; `srwl.CalcPartTrajFromKickMatr(_prtTrj,_inKickM,_inPrec)` [srwlib.py:12121]

## 2. Magnetic fields / sources

- `SRWLMagFld` base [srwlib.py:210]
- `SRWLMagFld3D(...)` [213]; `.add_const(_bx,_by,_bz)` [248]; `.save_ascii(...)` [260]
- `SRWLMagFldM(_G=0,_m=2,_n_or_s='n',_Leff=0,_Ledge=0,_R=0)` [277]
- `SRWLMagFldS(_B=0,_Leff=0)` [297]
- `SRWLMagFldH(_n=1,_h_or_v='v',_B=0,_ph=0,_s=1,_a=1)` [308]
- `SRWLMagFldU(_arHarm=None,_per=0,_nPer=0)` [327]; `.allocate(_nHarm)` [340]; `.set_sin(_per=0.02,_len=1,_bx=0,_by=0,_phx=0,_phy=0,_sx=1,_sy=1)` [347]; `.get_K()` [366]; `.K_2_B(K)` [377]; `.get_E1(_en_elec=3.,_unit='eV')` [383]; `.E1_2_K(...)` [393]; `.E1_2_B(...)` [403]
- `SRWLMagFldC(...)` [412]; `.allocate(_nElem)` [533]; `.add(_mag,...)` [543]; `.combine(_magCnt)` [599]
- `SRWLGsnBm(...)` [745]; `SRWLPtSrc(...)` [785]
- C-bound: `srwl.CalcMagnField(_outMagFld3DC,_inMagFldC,_inPrec)` [12093]; `srwl.UtiUndFromMagFldTab(...)` [12395]; `srwl.UtiUndFindMagFldInterpInds(...)` [cpp]
- Helpers: `srwl_uti_src.py` (`srwl_uti_src_e_beam_predef`, `srwl_uti_src_e_beam`, `srwl_uti_src_sph_wave`); `srwl_uti_mag.py`; `uti_mag.py` (`uti_und_keff`, `uti_und_e1_from_k`); `srwl_uti_und.py`; `srwl_uti_brightness.py` (`CalcFluxUnd`, `CalcBrightnessUnd`, `getK`, `KtoE`, ...)

## 3. Radiation & wavefront

- `SRWLRadMesh(...)` [805]; `.set_from_other` [847]; `.is_equal` [866]; `.get_dep_type()` [913]; `.copy()` [924]
- `SRWLStokes(...)` [928]; `.allocate(...)` [988]; `.add_stokes(...)` [1041]; `.to_int(_pol=6)` [1662]; `.to_deg_coh(...)` [1705]; `.extr_save_pol_comp(...)` [2152]
- `SRWLWfr(...)` [2205]; `.allocate(_ne,_nx,_ny,_EXNeeded=1,_EYNeeded=1,_typeE='f',_backupNeeded=0)` [2290]; `.delE(...)` [2342]; `.addE(...)` [2374]; `.calc_stokes(...)` [2464]; `.sim_src_offset(...)` [2808]
- `SRWLDet(...)` [6782]; `.treat_int(_stk,_mesh=None,_ord_interp=0)` [6821]; `.get_mesh()` [6876]
- C-bound: `srwl.CalcElecFieldSR(_wfr,_inPrtTrj,_inMagFldC,_inPrec)` [12133]; `srwl.CalcElecFieldGaussian(_wfr,_inGsnBm,_inPrec)` [12161]; `srwl.CalcElecFieldPointSrc(...)` [12170]; `srwl.CalcStokesUR(...)` [12179]; `srwl.CalcPowDenSR(...)` [12194]; `srwl.CalcIntFromElecField(_arI,_inWfr,_inPol,_inIntType,_inDepType,_inE,_inX,_inY)` [12212]; `srwl.PropagElecField(_wfr,_inOptC)` [12299]; `srwl.ResizeElecField(...)` [12255]; `srwl.ResizeElecFieldMesh(...)` [12284]; `srwl.SetRepresElecField(...)` [12293]; `srwl.ProcElecField(...)` [cpp:5209]; `srwl.CalcTransm(...)` [12247]; `srwl.UtiFFT(...)` [12306]; `srwl.UtiConvWithGaussian(...)` [12324]; `srwl.UtiIntInf(...)` [12347]; `srwl.UtiIntProc(...)` [12369]; `srwl.UtiVer()` [cpp:5960]

## 4. Optical elements

- `SRWLOpt` base [2865]; `SRWLOptD(_L=0,_treat=0)` [2913]; `SRWLOptA(_shape='r',_ap_or_ob='a',_Dx=0,_Dy=0,_x=0,_y=0)` [2924]; `SRWLOptL(_Fx=1e+23,_Fy=1e+23,_x=0,_y=0)` [2943]; `SRWLOptAng(...)` [2958]; `SRWLOptShift(...)` [2969]; `SRWLOptZP(...)` [2980]; `SRWLOptWG(...)` [3035]; `SRWLOptT(...)` [3052]; `SRWLOptR(...)` [3269]
- Mirrors: `SRWLOptMir` base [3314]; `SRWLOptMirPl` [3514]; `SRWLOptMirEl` [3567]; `SRWLOptMirHyp` [3632]; `SRWLOptMirPar` [3702]; `SRWLOptMirSph` [3767]; `SRWLOptMirTor` [3822]
- `SRWLOptG(...)` [3881] — grating (`cff2ang`, `ang2cff`, `angcff2en`, `find_orient`)
- `SRWLOptCryst(...)` [4082] — crystal (`set_orient`, `find_orient`, `get_ang_inc`, `estim_en_fr_ang_inc`)
- `SRWLOptC(_arOpt=None,_arProp=None)` [4419] — container (`.allocate`, `.append_drift`, `.get_orient_lab_fr`, `.randomize`)
- `SRWLOptI(...)` [4556] — interferometer

## 5. High-level beamline (`srwl_bl.py`)

- `SRWLBeamline(_name='',...)` [L58]
  - setters: `set_e_beam` [158], `set_und_sin` [308], `set_mag_multipole` [344], `set_mag_kick` [394], `set_und_tab_total` [427], `set_und_tab` [531], `set_und_per_from_tab` [701], `set_mag_tab` [720], `set_gsn_beam` [741], `set_pt_src` [780], `set_optics` [797], `set_detector` [828]
  - calcs: `calc_mag_fld` [862], `calc_el_trj` [921], `calc_int_from_wfr` [981], `calc_sr_se` [1037], `calc_rad_gsn` [1168], `calc_rad_pt_src` [1284], `calc_ur_spec_me` [1473], `calc_arb_spec_me` [1554], `calc_pow_den` [1643], `calc_und_oper_tab` [1695], `calc_wfr_prop` [1939], `calc_wfr_emit_prop_me` [2077], `calc_all` [2763]
- Module: `srwl_uti_parse_options` [4652], `srwl_uti_ext_options` [4518], `srwl_uti_std_options` [4081], `srwl_uti_merge_options` [4486]

## 6. Setup / utility helpers

- `srwl_opt_setup_CRL` [4590]; `_saw_tooth_lens` [4855]; `_cyl_fiber` [5113]; `_mask` [5214]; `_Hartmann_sensor` [5406]; `_Hartmann_sensor_dev` [5601, under dev]; `_surf_height_1d` [5795]; `_surf_height_2d` [6062]; `_bumps` [6310]; `_transit_reg` [6515]; `_gen_transm` [6645]; `_zp_tilt` [6734, under dev]
- Sample/objects: `srwl_uti_smp.py` (`SRWLUtiSmp`, `srwl_opt_setup_transm_from_file`, `srwl_opt_setup_smp_rnd_obj2d`, `srwl_opt_setup_transm_from_obj3d`); `srwl_uti_smp_rnd_obj2d.py`; `srwl_uti_smp_rnd_obj3d.py`; `srwl_uti_opt.py` (fractal/PSD surfaces)
- Crystal: `srwl_uti_cryst.py` (`srwl_uti_cryst_ASF`, `_pl_sp`, `_pol_f`)
- I/O & math (`srwlib.py`): `srwl_uti_ph_en_conv` [6893]; `srwl_uti_save_intens_ascii` [7032]; `_read_intens_ascii` [7112]; `_save_intens_hdf5` [7144]; `_read_intens_hdf5` [7259]; `_save_intens` [7358]; `_read_intens` [7369]; `_save_wfr_hdf5` [7744]; `_read_mag_fld_3d` [8082]; `srwl_wfr_prop_drifts` [8189]; `srwl_wfr_from_intens` [8331]; `srwl_wfr_csd_avg` [8520]; `srwl_wfr_cmd` [8641]; `srwl_wfr_emit_prop_multi_e` [8734]
- `uti_math.py` (`fwhm`, `matr_prod`, `interp_1d/2d`, `trf_rotation`, `get_dist_*`); `uti_io.py`; `uti_plot.py` (`uti_plot_init`, `uti_plot1d`, `uti_plot2d`, `uti_plot_show`); `uti_parse.py`; `uti_math_eigen.py`; `uti_io_genesis.py`

---

## Notes

- `srwl.*` is the compiled `srwlpy` extension.
- Deprecated/obsolete in source: `srwl_uti_parse_options_obs`, `setup_source`, `srwl_opt_setup_surf_height_1d_old`, `uti_plot_com` loaders.
- Under dev: `srwl_opt_setup_Hartmann_sensor_dev`, `srwl_opt_setup_zp_tilt`; several `add_stokes`/`addE` interp methods raise "not implemented".
- C-bound signatures are positional forms from the binding/help strings; `ProcElecField`/`UtiUndFindMagFldInterpInds` have no help string.
