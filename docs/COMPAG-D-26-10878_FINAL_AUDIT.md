> **历史文件：** 本审计基于早期 v5 版本，仅用于追溯，不作为当前投稿依据。当前最终审计请使用 `COMPAG-D-26-10878_FINAL_AUDIT_20261129.md`；当前提交包为 `revision_data/deliverables/COMPAG-D-26-10878_Submission_Package_20261129.zip`。

# COMPAG-D-26-10878 Final v5 Audit

- Checks: 384
- Passed: 384
- Failed: 0

## Failures

- None

## Check list

| Check | Result | Detail |
|---|---|---|
| split sizes | PASS | (13, 4, 6) |
| split disjoint | PASS |  |
| split union | PASS |  |
| split plant counts | PASS | {'train': 203, 'val': 60, 'test': 102, 'total': 365} |
| split totals | PASS | {'train': {'scenes': 13, 'plants': 203}, 'val': {'scenes': 4, 'plants': 60}, 'test': {'scenes': 6, 'plants': 102}, 'total': {'scenes': 23, 'plants': 365}} |
| no stale 198/360 note | PASS | ['Test and validation plant counts match the paper (102 and 60).', 'The corrected GT contains 365 valid instances, including 203 training plants.', 'All methods must use these exac |
| scene count per split | PASS | {'test': 102, 'train': 203, 'val': 60} |
| test scene counts | PASS | {'cloudR2': 8, 'cloudR5': 9, 'cloudR9': 20, 'cloudR12': 30, 'cloudR14': 19, 'cloudR18': 16} |
| registry 102 unique | PASS | 102 |
| registry scenes | PASS | ['cloudR12', 'cloudR14', 'cloudR18', 'cloudR2', 'cloudR5', 'cloudR9'] |
| registry scene counts | PASS | {'cloudR12': 30, 'cloudR14': 19, 'cloudR18': 16, 'cloudR2': 8, 'cloudR5': 9, 'cloudR9': 20} |
| scene-method rows | PASS | 108 |
| scene-method configs | PASS |  |
| scene-method six scenes | PASS |  |
| scene-method unique | PASS |  |
| scene-method scene set | PASS | {'cloudR9', 'cloudR5', 'cloudR12', 'cloudR2', 'cloudR14', 'cloudR18'} |
| scene gt totals | PASS |  |
| scene match bounds | PASS |  |
| scene probability bounds | PASS |  |
| scene coverage bounds | PASS |  |
| scene mae nonnegative | PASS |  |
| full plant rows | PASS | 1836 |
| full plant configs | PASS |  |
| full plant rows/config | PASS |  |
| full plant unique | PASS |  |
| full plant ids | PASS |  |
| per-plant match counts equal scene | PASS |  |
| matched iou min 0.5 | PASS | 0.5001 |
| matched traits finite | PASS |  |
| trait errors nonnegative | PASS |  |
| overall rows | PASS | 18 |
| overall counts equal per-plant | PASS |  |
| overall pooled iou | PASS |  |
| overall coverage | PASS |  |
| scene delta rows | PASS | 54 |
| delta f1 | PASS |  |
| delta iou | PASS |  |
| delta mae | PASS |  |
| watershed paired rows | PASS | 652 |
| watershed paired stats | PASS | 16 |
| watershed n set | PASS | {40, 48, 37, 38} |
| paired n RandLA-Net height_cm | PASS | (40, 40) |
| paired mean RandLA-Net height_cm | PASS | (np.float64(0.2811425000000001), 0.2811425000000001) |
| paired n RandLA-Net crown_diameter_mean_cm | PASS | (40, 40) |
| paired mean RandLA-Net crown_diameter_mean_cm | PASS | (np.float64(-4.348375), -4.348375) |
| paired n RandLA-Net volume_alpha_cm3 | PASS | (40, 40) |
| paired mean RandLA-Net volume_alpha_cm3 | PASS | (np.float64(-197.53131749999997), -197.53131750000003) |
| paired n RandLA-Net compactness | PASS | (40, 40) |
| paired mean RandLA-Net compactness | PASS | (np.float64(-0.001154999999999995), -0.001155) |
| paired n PointNet2-RGB height_cm | PASS | (48, 48) |
| paired mean PointNet2-RGB height_cm | PASS | (np.float64(0.21058333333333348), 0.2105833333333334) |
| paired n PointNet2-RGB crown_diameter_mean_cm | PASS | (48, 48) |
| paired mean PointNet2-RGB crown_diameter_mean_cm | PASS | (np.float64(-4.072633333333333), -4.072633333333333) |
| paired n PointNet2-RGB volume_alpha_cm3 | PASS | (48, 48) |
| paired mean PointNet2-RGB volume_alpha_cm3 | PASS | (np.float64(-303.64501249999995), -303.6450124999999) |
| paired n PointNet2-RGB compactness | PASS | (48, 48) |
| paired mean PointNet2-RGB compactness | PASS | (np.float64(-0.0015416666666666437), -0.0015416666666666) |
| paired n PointNeXt-L height_cm | PASS | (37, 37) |
| paired mean PointNeXt-L height_cm | PASS | (np.float64(-0.04369189189189175), -0.0436918918918917) |
| paired n PointNeXt-L crown_diameter_mean_cm | PASS | (37, 37) |
| paired mean PointNeXt-L crown_diameter_mean_cm | PASS | (np.float64(-4.214729729729729), -4.214729729729729) |
| paired n PointNeXt-L volume_alpha_cm3 | PASS | (37, 37) |
| paired mean PointNeXt-L volume_alpha_cm3 | PASS | (np.float64(-48.838378378378366), -48.838378378378366) |
| paired n PointNeXt-L compactness | PASS | (37, 37) |
| paired mean PointNeXt-L compactness | PASS | (np.float64(-0.0021378378378378326), -0.0021378378378378) |
| paired n PointGroup height_cm | PASS | (38, 38) |
| paired mean PointGroup height_cm | PASS | (np.float64(0.047828947368420874), 0.0478289473684208) |
| paired n PointGroup crown_diameter_mean_cm | PASS | (38, 38) |
| paired mean PointGroup crown_diameter_mean_cm | PASS | (np.float64(-1.28201052631579), -1.28201052631579) |
| paired n PointGroup volume_alpha_cm3 | PASS | (38, 38) |
| paired mean PointGroup volume_alpha_cm3 | PASS | (np.float64(-86.91777894736842), -86.91777894736842) |
| paired n PointGroup compactness | PASS | (38, 38) |
| paired mean PointGroup compactness | PASS | (np.float64(-5.526315789473697e-05), -5.526315789473687e-05) |
| independent n RandLA-Net height_cm | PASS | (np.int64(40), 40) |
| independent mean RandLA-Net height_cm | PASS |  |
| independent n RandLA-Net crown_diameter_mean_cm | PASS | (np.int64(40), 40) |
| independent mean RandLA-Net crown_diameter_mean_cm | PASS |  |
| independent n RandLA-Net volume_alpha_cm3 | PASS | (np.int64(40), 40) |
| independent mean RandLA-Net volume_alpha_cm3 | PASS |  |
| independent n RandLA-Net compactness | PASS | (np.int64(40), 40) |
| independent mean RandLA-Net compactness | PASS |  |
| independent n PointNet2-RGB height_cm | PASS | (np.int64(48), 48) |
| independent mean PointNet2-RGB height_cm | PASS |  |
| independent n PointNet2-RGB crown_diameter_mean_cm | PASS | (np.int64(48), 48) |
| independent mean PointNet2-RGB crown_diameter_mean_cm | PASS |  |
| independent n PointNet2-RGB volume_alpha_cm3 | PASS | (np.int64(48), 48) |
| independent mean PointNet2-RGB volume_alpha_cm3 | PASS |  |
| independent n PointNet2-RGB compactness | PASS | (np.int64(48), 48) |
| independent mean PointNet2-RGB compactness | PASS |  |
| independent n PointNeXt-L height_cm | PASS | (np.int64(37), 37) |
| independent mean PointNeXt-L height_cm | PASS |  |
| independent n PointNeXt-L crown_diameter_mean_cm | PASS | (np.int64(37), 37) |
| independent mean PointNeXt-L crown_diameter_mean_cm | PASS |  |
| independent n PointNeXt-L volume_alpha_cm3 | PASS | (np.int64(37), 37) |
| independent mean PointNeXt-L volume_alpha_cm3 | PASS |  |
| independent n PointNeXt-L compactness | PASS | (np.int64(37), 37) |
| independent mean PointNeXt-L compactness | PASS |  |
| independent n PointGroup height_cm | PASS | (np.int64(38), 38) |
| independent mean PointGroup height_cm | PASS |  |
| independent n PointGroup crown_diameter_mean_cm | PASS | (np.int64(38), 38) |
| independent mean PointGroup crown_diameter_mean_cm | PASS |  |
| independent n PointGroup volume_alpha_cm3 | PASS | (np.int64(38), 38) |
| independent mean PointGroup volume_alpha_cm3 | PASS |  |
| independent n PointGroup compactness | PASS | (np.int64(38), 38) |
| independent mean PointGroup compactness | PASS |  |
| all-method paired rows | PASS | 1700 |
| all-method stats | PASS | 36 |
| all-method pairs | PASS |  |
| all paired n RandLA-Net watershed height_cm | PASS | (40, 40) |
| all paired mean RandLA-Net watershed height_cm | PASS |  |
| all paired n RandLA-Net watershed crown_diameter_mean_cm | PASS | (40, 40) |
| all paired mean RandLA-Net watershed crown_diameter_mean_cm | PASS |  |
| all paired n RandLA-Net watershed volume_alpha_cm3 | PASS | (40, 40) |
| all paired mean RandLA-Net watershed volume_alpha_cm3 | PASS |  |
| all paired n RandLA-Net watershed compactness | PASS | (40, 40) |
| all paired mean RandLA-Net watershed compactness | PASS |  |
| all paired n RandLA-Net meanshift height_cm | PASS | (68, 68) |
| all paired mean RandLA-Net meanshift height_cm | PASS |  |
| all paired n RandLA-Net meanshift crown_diameter_mean_cm | PASS | (68, 68) |
| all paired mean RandLA-Net meanshift crown_diameter_mean_cm | PASS |  |
| all paired n RandLA-Net meanshift volume_alpha_cm3 | PASS | (68, 68) |
| all paired mean RandLA-Net meanshift volume_alpha_cm3 | PASS |  |
| all paired n RandLA-Net meanshift compactness | PASS | (68, 68) |
| all paired mean RandLA-Net meanshift compactness | PASS |  |
| all paired n PointNet2-RGB watershed height_cm | PASS | (48, 48) |
| all paired mean PointNet2-RGB watershed height_cm | PASS |  |
| all paired n PointNet2-RGB watershed crown_diameter_mean_cm | PASS | (48, 48) |
| all paired mean PointNet2-RGB watershed crown_diameter_mean_cm | PASS |  |
| all paired n PointNet2-RGB watershed volume_alpha_cm3 | PASS | (48, 48) |
| all paired mean PointNet2-RGB watershed volume_alpha_cm3 | PASS |  |
| all paired n PointNet2-RGB watershed compactness | PASS | (48, 48) |
| all paired mean PointNet2-RGB watershed compactness | PASS |  |
| all paired n PointNet2-RGB meanshift height_cm | PASS | (71, 71) |
| all paired mean PointNet2-RGB meanshift height_cm | PASS |  |
| all paired n PointNet2-RGB meanshift crown_diameter_mean_cm | PASS | (71, 71) |
| all paired mean PointNet2-RGB meanshift crown_diameter_mean_cm | PASS |  |
| all paired n PointNet2-RGB meanshift volume_alpha_cm3 | PASS | (71, 71) |
| all paired mean PointNet2-RGB meanshift volume_alpha_cm3 | PASS |  |
| all paired n PointNet2-RGB meanshift compactness | PASS | (71, 71) |
| all paired mean PointNet2-RGB meanshift compactness | PASS |  |
| all paired n PointNeXt-L watershed height_cm | PASS | (37, 37) |
| all paired mean PointNeXt-L watershed height_cm | PASS |  |
| all paired n PointNeXt-L watershed crown_diameter_mean_cm | PASS | (37, 37) |
| all paired mean PointNeXt-L watershed crown_diameter_mean_cm | PASS |  |
| all paired n PointNeXt-L watershed volume_alpha_cm3 | PASS | (37, 37) |
| all paired mean PointNeXt-L watershed volume_alpha_cm3 | PASS |  |
| all paired n PointNeXt-L watershed compactness | PASS | (37, 37) |
| all paired mean PointNeXt-L watershed compactness | PASS |  |
| all paired n PointNeXt-L meanshift height_cm | PASS | (58, 58) |
| all paired mean PointNeXt-L meanshift height_cm | PASS |  |
| all paired n PointNeXt-L meanshift crown_diameter_mean_cm | PASS | (58, 58) |
| all paired mean PointNeXt-L meanshift crown_diameter_mean_cm | PASS |  |
| all paired n PointNeXt-L meanshift volume_alpha_cm3 | PASS | (58, 58) |
| all paired mean PointNeXt-L meanshift volume_alpha_cm3 | PASS |  |
| all paired n PointNeXt-L meanshift compactness | PASS | (58, 58) |
| all paired mean PointNeXt-L meanshift compactness | PASS |  |
| all paired n PointGroup native height_cm | PASS | (20, 20) |
| all paired mean PointGroup native height_cm | PASS |  |
| all paired n PointGroup native crown_diameter_mean_cm | PASS | (20, 20) |
| all paired mean PointGroup native crown_diameter_mean_cm | PASS |  |
| all paired n PointGroup native volume_alpha_cm3 | PASS | (20, 20) |
| all paired mean PointGroup native volume_alpha_cm3 | PASS |  |
| all paired n PointGroup native compactness | PASS | (20, 20) |
| all paired mean PointGroup native compactness | PASS |  |
| all paired n PointGroup watershed height_cm | PASS | (38, 38) |
| all paired mean PointGroup watershed height_cm | PASS |  |
| all paired n PointGroup watershed crown_diameter_mean_cm | PASS | (38, 38) |
| all paired mean PointGroup watershed crown_diameter_mean_cm | PASS |  |
| all paired n PointGroup watershed volume_alpha_cm3 | PASS | (38, 38) |
| all paired mean PointGroup watershed volume_alpha_cm3 | PASS |  |
| all paired n PointGroup watershed compactness | PASS | (38, 38) |
| all paired mean PointGroup watershed compactness | PASS |  |
| all paired n PointGroup meanshift height_cm | PASS | (45, 45) |
| all paired mean PointGroup meanshift height_cm | PASS |  |
| all paired n PointGroup meanshift crown_diameter_mean_cm | PASS | (45, 45) |
| all paired mean PointGroup meanshift crown_diameter_mean_cm | PASS |  |
| all paired n PointGroup meanshift volume_alpha_cm3 | PASS | (45, 45) |
| all paired mean PointGroup meanshift volume_alpha_cm3 | PASS |  |
| all paired n PointGroup meanshift compactness | PASS | (45, 45) |
| all paired mean PointGroup meanshift compactness | PASS |  |
| effect decomposition rows | PASS | 9 |
| effect new PointGroup meanshift | PASS | (42, 42) |
| effect lost PointGroup meanshift | PASS | (3, 3) |
| effect conditional iou PointGroup meanshift | PASS | (0.007008888888888889, 0.0070088888888888) |
| effect new PointGroup native | PASS | (22, 22) |
| effect lost PointGroup native | PASS | (0, 0) |
| effect conditional iou PointGroup native | PASS | (0.001589999999999997, 0.0015899999999999) |
| effect new PointGroup watershed | PASS | (42, 42) |
| effect lost PointGroup watershed | PASS | (2, 2) |
| effect conditional iou PointGroup watershed | PASS | (0.014589473684210529, 0.0145894736842105) |
| effect new PointNeXt-L meanshift | PASS | (18, 18) |
| effect lost PointNeXt-L meanshift | PASS | (3, 3) |
| effect conditional iou PointNeXt-L meanshift | PASS | (0.015915517241379313, 0.0159155172413793) |
| effect new PointNeXt-L watershed | PASS | (38, 38) |
| effect lost PointNeXt-L watershed | PASS | (1, 1) |
| effect conditional iou PointNeXt-L watershed | PASS | (0.03920810810810811, 0.0392081081081081) |
| effect new PointNet2-RGB meanshift | PASS | (17, 17) |
| effect lost PointNet2-RGB meanshift | PASS | (2, 2) |
| effect conditional iou PointNet2-RGB meanshift | PASS | (0.019178873239436626, 0.0191788732394366) |
| effect new PointNet2-RGB watershed | PASS | (44, 44) |
| effect lost PointNet2-RGB watershed | PASS | (1, 1) |
| effect conditional iou PointNet2-RGB watershed | PASS | (0.06922708333333334, 0.0692270833333333) |
| effect new RandLA-Net meanshift | PASS | (15, 15) |
| effect lost RandLA-Net meanshift | PASS | (3, 3) |
| effect conditional iou RandLA-Net meanshift | PASS | (0.0017514705882352905, 0.0017514705882352) |
| effect new RandLA-Net watershed | PASS | (40, 40) |
| effect lost RandLA-Net watershed | PASS | (1, 1) |
| effect conditional iou RandLA-Net watershed | PASS | (0.05432999999999999, 0.0543299999999999) |
| efficiency summary rows | PASS | 4 |
| efficiency scene rows | PASS | 24 |
| efficiency six scenes | PASS |  |
| efficiency scenes RandLA-Net | PASS | 6 |
| efficiency RandLA-Net semantic_ms | PASS | (np.float64(1114.35193332242), 1114.35193332242) |
| efficiency RandLA-Net base_cluster_ms | PASS | (np.float64(325.6632500027384), 325.6632500027384) |
| efficiency RandLA-Net adpv_overhead_ms | PASS | (np.float64(126.2874833337264), 126.28748333372641) |
| efficiency RandLA-Net total_adpv_ms | PASS | (np.float64(1690.159616662034), 1690.159616662034) |
| efficiency RandLA-Net relative_overhead_pct | PASS | (np.float64(7.589371807142167), 7.589371807142167) |
| efficiency RandLA-Net fps_base | PASS | (np.float64(0.7695424301304524), 0.7695424301304524) |
| efficiency RandLA-Net fps_adpv | PASS | (np.float64(0.7179435681334986), 0.7179435681334986) |
| efficiency RandLA-Net gpu_peak_mb | PASS | (np.float64(5983.841536000001), 5983.841536000001) |
| efficiency scenes PointNet2-RGB | PASS | 6 |
| efficiency PointNet2-RGB semantic_ms | PASS | (np.float64(884.7697166687188), 884.7697166687188) |
| efficiency PointNet2-RGB base_cluster_ms | PASS | (np.float64(290.87578333565034), 290.87578333565034) |
| efficiency PointNet2-RGB adpv_overhead_ms | PASS | (np.float64(125.89416665529522), 125.89416665529522) |
| efficiency PointNet2-RGB total_adpv_ms | PASS | (np.float64(1423.100416660115), 1423.100416660115) |
| efficiency PointNet2-RGB relative_overhead_pct | PASS | (np.float64(8.621258061506772), 8.621258061506772) |
| efficiency PointNet2-RGB fps_base | PASS | (np.float64(0.8915991369641437), 0.8915991369641437) |
| efficiency PointNet2-RGB fps_adpv | PASS | (np.float64(0.8279043678736736), 0.8279043678736736) |
| efficiency PointNet2-RGB gpu_peak_mb | PASS | (np.float64(6326.81728), 6326.81728) |
| efficiency scenes PointNeXt-L | PASS | 6 |
| efficiency PointNeXt-L semantic_ms | PASS | (np.float64(1451.1546166662204), 1451.1546166662204) |
| efficiency PointNeXt-L base_cluster_ms | PASS | (np.float64(290.7906333421124), 290.7906333421124) |
| efficiency PointNeXt-L adpv_overhead_ms | PASS | (np.float64(102.64774998358916), 102.64774998358916) |
| efficiency PointNeXt-L total_adpv_ms | PASS | (np.float64(1965.057266662673), 1965.0572666626733) |
| efficiency PointNeXt-L relative_overhead_pct | PASS | (np.float64(4.927455629076294), 4.927455629076294) |
| efficiency PointNeXt-L fps_base | PASS | (np.float64(0.5935695917286469), 0.5935695917286469) |
| efficiency PointNeXt-L fps_adpv | PASS | (np.float64(0.5684497365576178), 0.5684497365576178) |
| efficiency PointNeXt-L gpu_peak_mb | PASS | (np.float64(430.505984), 430.50598399999996) |
| efficiency scenes PointGroup | PASS | 6 |
| efficiency PointGroup semantic_ms | PASS | (np.float64(659.1784833338655), 659.1784833338655) |
| efficiency PointGroup base_cluster_ms | PASS | (np.float64(334.12900000500184), 334.12900000500184) |
| efficiency PointGroup adpv_overhead_ms | PASS | (np.float64(110.13603333655436), 110.13603333655435) |
| efficiency PointGroup total_adpv_ms | PASS | (np.float64(1225.4458833485842), 1225.4458833485842) |
| efficiency PointGroup relative_overhead_pct | PASS | (np.float64(9.85098506827422), 9.850985068274221) |
| efficiency PointGroup fps_base | PASS | (np.float64(1.2331504008357217), 1.2331504008357215) |
| efficiency PointGroup fps_adpv | PASS | (np.float64(1.125067738682048), 1.125067738682048) |
| efficiency PointGroup gpu_peak_mb | PASS | (np.float64(841.41952), 841.41952) |
| 18 configs in manifest | PASS | 18 |
| config exists RandLA-Net|watershed|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\randla_net_watershed_base_v5.yaml |
| config exists RandLA-Net|meanshift|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\randla_net_meanshift_base_v5.yaml |
| config exists PointNet2-RGB|watershed|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnet2_rgb_watershed_base_v5.yaml |
| config exists PointNet2-RGB|meanshift|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnet2_rgb_meanshift_base_v5.yaml |
| config exists PointNeXt-L|watershed|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnext_l_watershed_base_v5.yaml |
| config exists PointNeXt-L|meanshift|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnext_l_meanshift_base_v5.yaml |
| config exists PointGroup|native|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointgroup_native_base_v5.yaml |
| config exists PointGroup|watershed|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointgroup_watershed_base_v5.yaml |
| config exists PointGroup|meanshift|base | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointgroup_meanshift_base_v5.yaml |
| config exists RandLA-Net|watershed|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\randla_net_watershed_adpv_v5.yaml |
| config exists RandLA-Net|meanshift|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\randla_net_meanshift_adpv_v5.yaml |
| config exists PointNet2-RGB|watershed|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnet2_rgb_watershed_adpv_v5.yaml |
| config exists PointNet2-RGB|meanshift|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnet2_rgb_meanshift_adpv_v5.yaml |
| config exists PointNeXt-L|watershed|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnext_l_watershed_adpv_v5.yaml |
| config exists PointNeXt-L|meanshift|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointnext_l_meanshift_adpv_v5.yaml |
| config exists PointGroup|native|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointgroup_native_adpv_v5.yaml |
| config exists PointGroup|watershed|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointgroup_watershed_adpv_v5.yaml |
| config exists PointGroup|meanshift|adpv | PASS | <PROJECT_ROOT>/revision_data\final_v5\configs\pointgroup_meanshift_adpv_v5.yaml |
| config table rows | PASS | 18 |
| config hash RandLA-Net watershed base | PASS |  |
| config hash RandLA-Net meanshift base | PASS |  |
| config hash PointNet2-RGB watershed base | PASS |  |
| config hash PointNet2-RGB meanshift base | PASS |  |
| config hash PointNeXt-L watershed base | PASS |  |
| config hash PointNeXt-L meanshift base | PASS |  |
| config hash PointGroup native base | PASS |  |
| config hash PointGroup watershed base | PASS |  |
| config hash PointGroup meanshift base | PASS |  |
| config hash RandLA-Net watershed adpv | PASS |  |
| config hash RandLA-Net meanshift adpv | PASS |  |
| config hash PointNet2-RGB watershed adpv | PASS |  |
| config hash PointNet2-RGB meanshift adpv | PASS |  |
| config hash PointNeXt-L watershed adpv | PASS |  |
| config hash PointNeXt-L meanshift adpv | PASS |  |
| config hash PointGroup native adpv | PASS |  |
| config hash PointGroup watershed adpv | PASS |  |
| config hash PointGroup meanshift adpv | PASS |  |
| workbook sheets | PASS | ['S1_split', 'S2_registry', 'S3_scene_method', 'S3b_overall', 'S4_plant_method', 'S5_paired_ws', 'S5b_paired_all', 'S6_stats_ws', 'S6b_stats_all', 'S7_efficiency', 'S7b_eff_scene', |
| CSV rows Table_S1_Scene_Split.csv | PASS | 23 |
| Workbook rows S1_split | PASS | (24, 24) |
| CSV rows Table_S2_Test_Plant_Registry.csv | PASS | 102 |
| Workbook rows S2_registry | PASS | (103, 103) |
| CSV rows Table_S3_Scene_Method_Metrics.csv | PASS | 108 |
| Workbook rows S3_scene_method | PASS | (109, 109) |
| CSV rows Table_S3b_Overall_Method_Metrics.csv | PASS | 18 |
| Workbook rows S3b_overall | PASS | (19, 19) |
| CSV rows Table_S4_Scene_Plant_Method_Metrics.csv | PASS | 1836 |
| Workbook rows S4_plant_method | PASS | (1837, 1837) |
| CSV rows Table_S5_Paired_Trait_Data_Watershed.csv | PASS | 652 |
| Workbook rows S5_paired_ws | PASS | (653, 653) |
| CSV rows Table_S5b_Paired_Trait_Data_All_Methods.csv | PASS | 1700 |
| Workbook rows S5b_paired_all | PASS | (1701, 1701) |
| CSV rows Table_S6_Paired_Trait_Statistics_Watershed.csv | PASS | 16 |
| Workbook rows S6_stats_ws | PASS | (17, 17) |
| CSV rows Table_S6b_Paired_Trait_Statistics_All_Methods.csv | PASS | 36 |
| Workbook rows S6b_stats_all | PASS | (37, 37) |
| CSV rows Table_S7_Efficiency_Summary.csv | PASS | 4 |
| Workbook rows S7_efficiency | PASS | (5, 5) |
| CSV rows Table_S7b_Efficiency_Per_Scene.csv | PASS | 24 |
| Workbook rows S7b_eff_scene | PASS | (25, 25) |
| CSV rows Table_S8_Pairing_Flow_All_Methods.csv | PASS | 9 |
| Workbook rows S8_pairing | PASS | (10, 10) |
| CSV rows Table_S8_Config_Manifest.csv | PASS | 18 |
| Workbook rows S8b_configs | PASS | (19, 19) |
| CSV rows Table_S9_ADPV_Effect_Decomposition.csv | PASS | 9 |
| Workbook rows S9_effect_decomp | PASS | (10, 10) |
| supplement README S9 | PASS |  |
| Table2 rows | PASS | 18 |
| Table2 columns | PASS | ['model', 'method', 'config', 'precision', 'recall', 'f1', 'mIoU', 'instance_coverage', 'trait_coverage', 'MAE_count'] |
| Table2 F1 range | PASS |  |
| Table2 coverage range | PASS |  |
| Table3 rows | PASS | 4 |
| Table3 columns | PASS | ['Model', 'n', 'Height', 'Crown', 'Volume', 'Compactness'] |
| Table3 n values | PASS | [40, 48, 37, 38] |
| Table4_ablation.csv exists | PASS |  |
| Table5_sensitivity.csv exists | PASS |  |
| Table6_efficiency.csv exists | PASS |  |
| figure exists fig7_paired_trait_delta.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\fig7_paired_trait_delta.png |
| figure exists fig7_paired_trait_delta.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\fig7_paired_trait_delta.pdf |
| png opens fig7_paired_trait_delta | PASS |  |
| figure exists fig8_sensitivity_trainval.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\fig8_sensitivity_trainval.png |
| figure exists fig8_sensitivity_trainval.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\fig8_sensitivity_trainval.pdf |
| png opens fig8_sensitivity_trainval | PASS |  |
| figure exists fig10_efficiency_fixed_test.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\fig10_efficiency_fixed_test.png |
| figure exists fig10_efficiency_fixed_test.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\fig10_efficiency_fixed_test.pdf |
| png opens fig10_efficiency_fixed_test | PASS |  |
| figure exists figS_scene_method_delta_heatmap.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_scene_method_delta_heatmap.png |
| figure exists figS_scene_method_delta_heatmap.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_scene_method_delta_heatmap.pdf |
| png opens figS_scene_method_delta_heatmap | PASS |  |
| figure exists figS_scene_instance_miou_heatmap.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_scene_instance_miou_heatmap.png |
| figure exists figS_scene_instance_miou_heatmap.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_scene_instance_miou_heatmap.pdf |
| png opens figS_scene_instance_miou_heatmap | PASS |  |
| figure exists figS_adpv_effect_decomposition.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_adpv_effect_decomposition.png |
| figure exists figS_adpv_effect_decomposition.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_adpv_effect_decomposition.pdf |
| png opens figS_adpv_effect_decomposition | PASS |  |
| figure exists figS_paired_trait_identity.png | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_paired_trait_identity.png |
| figure exists figS_paired_trait_identity.pdf | PASS | <PROJECT_ROOT>/revision_data\final_v5\figures\figS_paired_trait_identity.pdf |
| png opens figS_paired_trait_identity | PASS |  |
| no replacement char report | PASS |  |
| no literal backslash-n report | PASS |  |
| no replacement char revised text | PASS |  |
| no literal backslash-n revised text | PASS |  |
| no replacement char cover letter | PASS |  |
| no literal backslash-n cover letter | PASS |  |
| no replacement char revision package | PASS |  |
| no literal backslash-n revision package | PASS |  |
| report 1836 | PASS |  |
| report 0/20 | PASS |  |
| report S4/S9 | PASS |  |
| report composition 0.0016 | PASS |  |
| revised S1-S9 | PASS |  |
| revised 0.9464 | PASS |  |
| revised composition effect | PASS |  |
| revised S4/S9 | PASS |  |
| revised no 14 scenario | PASS |  |
| revised no old 0.108 | PASS |  |
| revised no old 0.978 | PASS |  |
| cover prior id | PASS |  |
| cover S1-S9 | PASS |  |
| cover new submission | PASS |  |
| old doc deprecated | PASS |  |
| package S9 | PASS |  |
| package new figure | PASS |  |
| docx opens COMPAG-D-26-10878_Cover_Letter.docx | PASS |  |
| docx contains COMPAG-D-26-10878_Cover_Letter.docx: COMPAG-D-26-10878 | PASS |  |
| docx contains COMPAG-D-26-10878_Cover_Letter.docx: S1–S9 | PASS |  |
| docx opens COMPAG-D-26-10878_Revised_Manuscript_Text.docx | PASS |  |
| docx contains COMPAG-D-26-10878_Revised_Manuscript_Text.docx: S1–S9 | PASS |  |
| docx contains COMPAG-D-26-10878_Revised_Manuscript_Text.docx: composition effect | PASS |  |
| docx contains COMPAG-D-26-10878_Revised_Manuscript_Text.docx: 0.9464 | PASS |  |
| manifest rows MANIFEST.csv | PASS | 145 |
| manifest paths MANIFEST.csv | PASS | [] |
| manifest hashes MANIFEST.csv | PASS | [] |
| manifest rows COMPAG-D-26-10878_REVISION_MANIFEST.csv | PASS | 44 |
| manifest paths COMPAG-D-26-10878_REVISION_MANIFEST.csv | PASS | [] |
| manifest hashes COMPAG-D-26-10878_REVISION_MANIFEST.csv | PASS | [] |
