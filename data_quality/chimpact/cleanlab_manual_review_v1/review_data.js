// Public reviewer metadata only. Source: existing MASTER_REVIEW.csv; no case resampling.
window.REVIEW_DATA = {
  "package_id": "chimpact_cleanlab_review_v1",
  "schema_version": 1,
  "master_sha256": "acc5a5f75d5b3a771332dc3ba4c44941ca615389eda9ef046dfcba606d173a1f",
  "cases": [
    {
      "review_id": "case_0001",
      "sample_id": "Azibo_ObsChimp_2017_09_04_a_clip_28000_29000__f000790__chimpc595f062-bf4d-49a0-93ed-c1f0e9875421",
      "video_filename": "Azibo_ObsChimp_2017_09_04_a_clip_28000_29000.mp4",
      "anchor_frame": "790",
      "timestamp_seconds": "31.6",
      "chimp_track_id": "c595f062-bf4d-49a0-93ed-c1f0e9875421",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0001/review_clip.mp4",
      "anchor_image": "cases/case_0001/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0002",
      "sample_id": "Azibo_ObsChimp_2017_02_27_a_clip_4000_5000__f000510__chimp930d2db9-3529-4fd1-91d7-0d25fe148519",
      "video_filename": "Azibo_ObsChimp_2017_02_27_a_clip_4000_5000.mp4",
      "anchor_frame": "510",
      "timestamp_seconds": "20.4",
      "chimp_track_id": "930d2db9-3529-4fd1-91d7-0d25fe148519",
      "given_labels": [
        "eating"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0002/review_clip.mp4",
      "anchor_image": "cases/case_0002/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0003",
      "sample_id": "Azibo_ObsChimp_2017_09_13_b_clip_23000_24000__f000670__chimpea10fa05-d700-4bc4-b797-92b4114fe0a6",
      "video_filename": "Azibo_ObsChimp_2017_09_13_b_clip_23000_24000.mp4",
      "anchor_frame": "670",
      "timestamp_seconds": "13.4",
      "chimp_track_id": "ea10fa05-d700-4bc4-b797-92b4114fe0a6",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0003/review_clip.mp4",
      "anchor_image": "cases/case_0003/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0004",
      "sample_id": "Azibo_ObsChimp_2018_06_26_a_clip_6000_7000__f000630__chimpba6d2b0b-6e6d-4520-bf61-6dae867604ad",
      "video_filename": "Azibo_ObsChimp_2018_06_26_a_clip_6000_7000.mp4",
      "anchor_frame": "630",
      "timestamp_seconds": "25.2",
      "chimp_track_id": "ba6d2b0b-6e6d-4520-bf61-6dae867604ad",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0004/review_clip.mp4",
      "anchor_image": "cases/case_0004/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0005",
      "sample_id": "Azibo_ObsChimp_2016_08_02_c_clip_27000_28000__f000830__chimpf526e500-f4e0-4227-8b22-b4ab075372fe",
      "video_filename": "Azibo_ObsChimp_2016_08_02_c_clip_27000_28000.mp4",
      "anchor_frame": "830",
      "timestamp_seconds": "33.2",
      "chimp_track_id": "f526e500-f4e0-4227-8b22-b4ab075372fe",
      "given_labels": [
        "carrying",
        "moving"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0005/review_clip.mp4",
      "anchor_image": "cases/case_0005/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0006",
      "sample_id": "Azibo_ObsChimp_2017_09_07_a_clip_11000_12000__f000620__chimpe960c9d1-b890-431b-b1c5-63e248f46928",
      "video_filename": "Azibo_ObsChimp_2017_09_07_a_clip_11000_12000.mp4",
      "anchor_frame": "620",
      "timestamp_seconds": "24.8",
      "chimp_track_id": "e960c9d1-b890-431b-b1c5-63e248f46928",
      "given_labels": [
        "being groomed"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0006/review_clip.mp4",
      "anchor_image": "cases/case_0006/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0007",
      "sample_id": "Azibo_ObsChimp_2017_06_14_c_clip_0_1000__f000770__chimpf989abec-2336-41e9-9b10-e30b1bf83704",
      "video_filename": "Azibo_ObsChimp_2017_06_14_c_clip_0_1000.mp4",
      "anchor_frame": "770",
      "timestamp_seconds": "30.8",
      "chimp_track_id": "f989abec-2336-41e9-9b10-e30b1bf83704",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "manipulating object",
      "review_question": "Is the target chimp handling an inanimate object in a way that satisfies ChimpACT manipulating-object criteria, excluding the eating act?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0007/review_clip.mp4",
      "anchor_image": "cases/case_0007/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0008",
      "sample_id": "Azibo_ObsChimp_2017_02_27_a_clip_21000_22000__f000450__chimp893e8876-4562-4958-ae08-a335ff01db24",
      "video_filename": "Azibo_ObsChimp_2017_02_27_a_clip_21000_22000.mp4",
      "anchor_frame": "450",
      "timestamp_seconds": "18",
      "chimp_track_id": "893e8876-4562-4958-ae08-a335ff01db24",
      "given_labels": [
        "eating",
        "climbing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the target chimp perform horizontal travel in addition to/instead of vertical climbing at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0008/review_clip.mp4",
      "anchor_image": "cases/case_0008/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0009",
      "sample_id": "Azibo_ObsChimp_2015_11_25_d_clip_5000_6000__f000310__chimpa7e84f41-091e-43f5-afdc-0a70cc9ab1e2",
      "video_filename": "Azibo_ObsChimp_2015_11_25_d_clip_5000_6000.mp4",
      "anchor_frame": "310",
      "timestamp_seconds": "12.4",
      "chimp_track_id": "a7e84f41-091e-43f5-afdc-0a70cc9ab1e2",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0009/review_clip.mp4",
      "anchor_image": "cases/case_0009/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0010",
      "sample_id": "Azibo_ObsChimp_2016_10_27_c_clip_6000_7000__f000100__chimp947ca275-6560-4d1b-9fc7-1aa0045e8a1b",
      "video_filename": "Azibo_ObsChimp_2016_10_27_c_clip_6000_7000.mp4",
      "anchor_frame": "100",
      "timestamp_seconds": "4",
      "chimp_track_id": "947ca275-6560-4d1b-9fc7-1aa0045e8a1b",
      "given_labels": [
        "resting",
        "touching"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0010/review_clip.mp4",
      "anchor_image": "cases/case_0010/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0011",
      "sample_id": "Azibo_ObsChimp_2016_08_02_c_clip_26000_27000__f000520__chimpf14b8b0f-0dbf-4481-a130-c3159db72617",
      "video_filename": "Azibo_ObsChimp_2016_08_02_c_clip_26000_27000.mp4",
      "anchor_frame": "520",
      "timestamp_seconds": "20.8",
      "chimp_track_id": "f14b8b0f-0dbf-4481-a130-c3159db72617",
      "given_labels": [
        "grooming"
      ],
      "candidate_class": "embracing",
      "review_question": "Does the TARGET embrace another chimp with its arms, rather than merely touch, support or carry it?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0011/review_clip.mp4",
      "anchor_image": "cases/case_0011/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0012",
      "sample_id": "Azibo_ObsChimp_2017_02_27_a_clip_3000_4000__f000290__chimp32f35e40-ea8c-473c-b0d7-217d313b6d89",
      "video_filename": "Azibo_ObsChimp_2017_02_27_a_clip_3000_4000.mp4",
      "anchor_frame": "290",
      "timestamp_seconds": "11.6",
      "chimp_track_id": "32f35e40-ea8c-473c-b0d7-217d313b6d89",
      "given_labels": [
        "eating",
        "moving"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0012/review_clip.mp4",
      "anchor_image": "cases/case_0012/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0013",
      "sample_id": "Azibo_ObsChimp_2016_05_29_d_clip_3000_4000__f000350__chimp507d8aef-60e0-4699-a223-a92ea7a4139b",
      "video_filename": "Azibo_ObsChimp_2016_05_29_d_clip_3000_4000.mp4",
      "anchor_frame": "350",
      "timestamp_seconds": "14",
      "chimp_track_id": "507d8aef-60e0-4699-a223-a92ea7a4139b",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0013/review_clip.mp4",
      "anchor_image": "cases/case_0013/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0014",
      "sample_id": "Azibo_ObsChimp_2017_11_10_clip_15000_16000__f000690__chimp34306c20-409f-439a-bd1b-54c65e86cb48",
      "video_filename": "Azibo_ObsChimp_2017_11_10_clip_15000_16000.mp4",
      "anchor_frame": "690",
      "timestamp_seconds": "27.6",
      "chimp_track_id": "34306c20-409f-439a-bd1b-54c65e86cb48",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0014/review_clip.mp4",
      "anchor_image": "cases/case_0014/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0015",
      "sample_id": "Azibo_ObsChimp_2017_11_10_clip_18000_19000__f000570__chimpff3cff61-21f4-4096-b9ea-fe6cd6483a33",
      "video_filename": "Azibo_ObsChimp_2017_11_10_clip_18000_19000.mp4",
      "anchor_frame": "570",
      "timestamp_seconds": "22.8",
      "chimp_track_id": "ff3cff61-21f4-4096-b9ea-fe6cd6483a33",
      "given_labels": [
        "sleeping",
        "touching"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0015/review_clip.mp4",
      "anchor_image": "cases/case_0015/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0016",
      "sample_id": "Azibo_ObsChimp_2016_08_15_b_clip_0_1000__f000890__chimped563399-7e96-4e29-b4c1-4d993c88d974",
      "video_filename": "Azibo_ObsChimp_2016_08_15_b_clip_0_1000.mp4",
      "anchor_frame": "890",
      "timestamp_seconds": "35.6",
      "chimp_track_id": "ed563399-7e96-4e29-b4c1-4d993c88d974",
      "given_labels": [
        "moving",
        "carrying"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0016/review_clip.mp4",
      "anchor_image": "cases/case_0016/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0017",
      "sample_id": "Azibo_ObsChimp_2017_06_23_a_clip_17000_18000__f000720__chimp3ef1548f-6a77-48c1-ab5c-08b802a8b338",
      "video_filename": "Azibo_ObsChimp_2017_06_23_a_clip_17000_18000.mp4",
      "anchor_frame": "720",
      "timestamp_seconds": "14.4",
      "chimp_track_id": "3ef1548f-6a77-48c1-ab5c-08b802a8b338",
      "given_labels": [
        "embracing"
      ],
      "candidate_class": "embracing",
      "review_question": "Does the TARGET embrace another chimp with its arms, rather than merely touch, support or carry it?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0017/review_clip.mp4",
      "anchor_image": "cases/case_0017/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0018",
      "sample_id": "Azibo_ObsChimp_2016_08_04_a_clip_4000_5000__f000930__chimpae34566d-770a-427e-9771-6faad7e5d877",
      "video_filename": "Azibo_ObsChimp_2016_08_04_a_clip_4000_5000.mp4",
      "anchor_frame": "930",
      "timestamp_seconds": "37.2",
      "chimp_track_id": "ae34566d-770a-427e-9771-6faad7e5d877",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0018/review_clip.mp4",
      "anchor_image": "cases/case_0018/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0019",
      "sample_id": "Azibo_ObsNatascha_2018_07_16_c_clip_0_1000__f000200__chimp6fa7f52b-382d-4fc0-a831-5105f440fd51",
      "video_filename": "Azibo_ObsNatascha_2018_07_16_c_clip_0_1000.mp4",
      "anchor_frame": "200",
      "timestamp_seconds": "8",
      "chimp_track_id": "6fa7f52b-382d-4fc0-a831-5105f440fd51",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0019/review_clip.mp4",
      "anchor_image": "cases/case_0019/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0020",
      "sample_id": "Azibo_ObsChimp_2016_08_02_c_clip_21000_22000__f000540__chimpa397061c-c20e-4c9a-b607-944373e61f71",
      "video_filename": "Azibo_ObsChimp_2016_08_02_c_clip_21000_22000.mp4",
      "anchor_frame": "540",
      "timestamp_seconds": "21.6",
      "chimp_track_id": "a397061c-c20e-4c9a-b607-944373e61f71",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0020/review_clip.mp4",
      "anchor_image": "cases/case_0020/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0021",
      "sample_id": "Azibo_ObsChimp_2017_06_22_c_clip_1000_2000__f000670__chimp26ec6a16-55a0-4433-8d7c-568b1f35badf",
      "video_filename": "Azibo_ObsChimp_2017_06_22_c_clip_1000_2000.mp4",
      "anchor_frame": "670",
      "timestamp_seconds": "13.4",
      "chimp_track_id": "26ec6a16-55a0-4433-8d7c-568b1f35badf",
      "given_labels": [
        "climbing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the target chimp perform horizontal travel in addition to/instead of vertical climbing at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0021/review_clip.mp4",
      "anchor_image": "cases/case_0021/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0022",
      "sample_id": "Azibo_ObsChimp_2016_08_04_a_clip_2000_3000__f000760__chimp6f610637-0284-4b95-a626-5f3f103d56be",
      "video_filename": "Azibo_ObsChimp_2016_08_04_a_clip_2000_3000.mp4",
      "anchor_frame": "760",
      "timestamp_seconds": "30.4",
      "chimp_track_id": "6f610637-0284-4b95-a626-5f3f103d56be",
      "given_labels": [
        "being carried"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0022/review_clip.mp4",
      "anchor_image": "cases/case_0022/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0023",
      "sample_id": "Azibo_ObsChimp_2017_06_14_c_clip_0_1000__f000880__chimp7080801f-eaa8-4404-b813-61183ff5dcf1",
      "video_filename": "Azibo_ObsChimp_2017_06_14_c_clip_0_1000.mp4",
      "anchor_frame": "880",
      "timestamp_seconds": "35.2",
      "chimp_track_id": "7080801f-eaa8-4404-b813-61183ff5dcf1",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0023/review_clip.mp4",
      "anchor_image": "cases/case_0023/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0024",
      "sample_id": "Azibo_ObsChimp_2018_06_26_a_clip_4000_5000__f000550__chimpa0e737e1-07eb-4038-8d6a-7f01ae941ced",
      "video_filename": "Azibo_ObsChimp_2018_06_26_a_clip_4000_5000.mp4",
      "anchor_frame": "550",
      "timestamp_seconds": "22",
      "chimp_track_id": "a0e737e1-07eb-4038-8d6a-7f01ae941ced",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0024/review_clip.mp4",
      "anchor_image": "cases/case_0024/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0025",
      "sample_id": "Azibo_ObsChimp_2016_08_02_c_clip_21000_22000__f000940__chimp1fb76e3d-8904-49c3-9d72-20db1748f298",
      "video_filename": "Azibo_ObsChimp_2016_08_02_c_clip_21000_22000.mp4",
      "anchor_frame": "940",
      "timestamp_seconds": "37.6",
      "chimp_track_id": "1fb76e3d-8904-49c3-9d72-20db1748f298",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0025/review_clip.mp4",
      "anchor_image": "cases/case_0025/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0026",
      "sample_id": "Azibo_ObsChimp_2017_06_22_c_clip_28000_29000__f000390__chimp62189a1e-4e7a-4b25-b6c4-147e04897b16",
      "video_filename": "Azibo_ObsChimp_2017_06_22_c_clip_28000_29000.mp4",
      "anchor_frame": "390",
      "timestamp_seconds": "7.8",
      "chimp_track_id": "62189a1e-4e7a-4b25-b6c4-147e04897b16",
      "given_labels": [
        "sleeping"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0026/review_clip.mp4",
      "anchor_image": "cases/case_0026/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0027",
      "sample_id": "Azibo_ObsChimp_2017_09_13_b_clip_0_1000__f000550__chimp8897be5f-7917-4d79-8b87-1b1840ba0e55",
      "video_filename": "Azibo_ObsChimp_2017_09_13_b_clip_0_1000.mp4",
      "anchor_frame": "550",
      "timestamp_seconds": "11",
      "chimp_track_id": "8897be5f-7917-4d79-8b87-1b1840ba0e55",
      "given_labels": [
        "being carried"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0027/review_clip.mp4",
      "anchor_image": "cases/case_0027/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0028",
      "sample_id": "Azibo_ObsChimp_2017_09_13_b_clip_22000_23000__f000350__chimp2e6ef493-c088-43ba-9527-d72a0369a477",
      "video_filename": "Azibo_ObsChimp_2017_09_13_b_clip_22000_23000.mp4",
      "anchor_frame": "350",
      "timestamp_seconds": "7",
      "chimp_track_id": "2e6ef493-c088-43ba-9527-d72a0369a477",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0028/review_clip.mp4",
      "anchor_image": "cases/case_0028/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0029",
      "sample_id": "Azibo_ObsChimp_2017_05_27_b_clip_1000_2000__f000550__chimp49e1bea0-d66c-42d5-842a-1a0e1c0987fb",
      "video_filename": "Azibo_ObsChimp_2017_05_27_b_clip_1000_2000.mp4",
      "anchor_frame": "550",
      "timestamp_seconds": "22",
      "chimp_track_id": "49e1bea0-d66c-42d5-842a-1a0e1c0987fb",
      "given_labels": [
        "climbing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the target chimp perform horizontal travel in addition to/instead of vertical climbing at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0029/review_clip.mp4",
      "anchor_image": "cases/case_0029/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0030",
      "sample_id": "Azibo_ObsChimp_2017_09_07_a_clip_12000_13000__f000860__chimp4fdad844-1be2-4545-a885-3704df43e15c",
      "video_filename": "Azibo_ObsChimp_2017_09_07_a_clip_12000_13000.mp4",
      "anchor_frame": "860",
      "timestamp_seconds": "34.4",
      "chimp_track_id": "4fdad844-1be2-4545-a885-3704df43e15c",
      "given_labels": [
        "resting"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0030/review_clip.mp4",
      "anchor_image": "cases/case_0030/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0031",
      "sample_id": "Azibo_ObsChimp_2016_05_29_d_clip_1000_2000__f000110__chimp2b88665b-2102-42fe-9078-fbd8e587accb",
      "video_filename": "Azibo_ObsChimp_2016_05_29_d_clip_1000_2000.mp4",
      "anchor_frame": "110",
      "timestamp_seconds": "4.4",
      "chimp_track_id": "2b88665b-2102-42fe-9078-fbd8e587accb",
      "given_labels": [
        "moving",
        "manipulating object"
      ],
      "candidate_class": "manipulating object",
      "review_question": "Is the target chimp handling an inanimate object in a way that satisfies ChimpACT manipulating-object criteria, excluding the eating act?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0031/review_clip.mp4",
      "anchor_image": "cases/case_0031/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0032",
      "sample_id": "Azibo_ObsChimp_2017_06_23_a_clip_16000_17000__f000280__chimp187d4b3a-4b63-441e-b3d0-ed4fd7abef66",
      "video_filename": "Azibo_ObsChimp_2017_06_23_a_clip_16000_17000.mp4",
      "anchor_frame": "280",
      "timestamp_seconds": "5.6",
      "chimp_track_id": "187d4b3a-4b63-441e-b3d0-ed4fd7abef66",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0032/review_clip.mp4",
      "anchor_image": "cases/case_0032/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0033",
      "sample_id": "Azibo_ObsChimp_2017_11_10_clip_15000_16000__f000110__chimp6bd4f001-d5b4-4d88-995c-e70818a6057d",
      "video_filename": "Azibo_ObsChimp_2017_11_10_clip_15000_16000.mp4",
      "anchor_frame": "110",
      "timestamp_seconds": "4.4",
      "chimp_track_id": "6bd4f001-d5b4-4d88-995c-e70818a6057d",
      "given_labels": [
        "playing"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0033/review_clip.mp4",
      "anchor_image": "cases/case_0033/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0034",
      "sample_id": "Azibo_ObsChimp_2016_10_27_c_clip_7000_8000__f000690__chimp04982339-62da-4b83-ac9f-95e3c52ad711",
      "video_filename": "Azibo_ObsChimp_2016_10_27_c_clip_7000_8000.mp4",
      "anchor_frame": "690",
      "timestamp_seconds": "27.6",
      "chimp_track_id": "04982339-62da-4b83-ac9f-95e3c52ad711",
      "given_labels": [
        "playing"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0034/review_clip.mp4",
      "anchor_image": "cases/case_0034/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0035",
      "sample_id": "Azibo_ObsChimp_2017_02_27_a_clip_3000_4000__f000670__chimp1c033a62-6aba-44f5-974c-79a22bb6251d",
      "video_filename": "Azibo_ObsChimp_2017_02_27_a_clip_3000_4000.mp4",
      "anchor_frame": "670",
      "timestamp_seconds": "26.8",
      "chimp_track_id": "1c033a62-6aba-44f5-974c-79a22bb6251d",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0035/review_clip.mp4",
      "anchor_image": "cases/case_0035/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0036",
      "sample_id": "Azibo_ObsChimp_2017_09_13_b_clip_1000_2000__f000820__chimpe87d143e-6434-4863-b7a7-41f3fc3f527c",
      "video_filename": "Azibo_ObsChimp_2017_09_13_b_clip_1000_2000.mp4",
      "anchor_frame": "820",
      "timestamp_seconds": "16.4",
      "chimp_track_id": "e87d143e-6434-4863-b7a7-41f3fc3f527c",
      "given_labels": [
        "resting"
      ],
      "candidate_class": "embracing",
      "review_question": "Does the TARGET embrace another chimp with its arms, rather than merely touch, support or carry it?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0036/review_clip.mp4",
      "anchor_image": "cases/case_0036/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0037",
      "sample_id": "Azibo_ObsChimp_2016_08_02_c_clip_27000_28000__f000820__chimp69bf9d17-2b5a-42d4-b70c-bd7de934ddfd",
      "video_filename": "Azibo_ObsChimp_2016_08_02_c_clip_27000_28000.mp4",
      "anchor_frame": "820",
      "timestamp_seconds": "32.8",
      "chimp_track_id": "69bf9d17-2b5a-42d4-b70c-bd7de934ddfd",
      "given_labels": [
        "being carried"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0037/review_clip.mp4",
      "anchor_image": "cases/case_0037/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0038",
      "sample_id": "Azibo_ObsChimp_2016_08_04_a_clip_4000_5000__f000760__chimp7fec6a9a-3437-4ea8-a790-16db3ed09bb8",
      "video_filename": "Azibo_ObsChimp_2016_08_04_a_clip_4000_5000.mp4",
      "anchor_frame": "760",
      "timestamp_seconds": "30.4",
      "chimp_track_id": "7fec6a9a-3437-4ea8-a790-16db3ed09bb8",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0038/review_clip.mp4",
      "anchor_image": "cases/case_0038/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0039",
      "sample_id": "Azibo_ObsChimp_2015_11_25_d_clip_5000_6000__f000470__chimpbf120209-4637-4c52-94b8-0cbc55172de0",
      "video_filename": "Azibo_ObsChimp_2015_11_25_d_clip_5000_6000.mp4",
      "anchor_frame": "470",
      "timestamp_seconds": "18.8",
      "chimp_track_id": "bf120209-4637-4c52-94b8-0cbc55172de0",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0039/review_clip.mp4",
      "anchor_image": "cases/case_0039/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0040",
      "sample_id": "Azibo_ObsChimp_2017_06_14_c_clip_19000_19572__f000170__chimp94ee3525-043f-4e38-855a-f3ecea37bf07",
      "video_filename": "Azibo_ObsChimp_2017_06_14_c_clip_19000_19572.mp4",
      "anchor_frame": "170",
      "timestamp_seconds": "6.8",
      "chimp_track_id": "94ee3525-043f-4e38-855a-f3ecea37bf07",
      "given_labels": [
        "embracing"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0040/review_clip.mp4",
      "anchor_image": "cases/case_0040/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0041",
      "sample_id": "Azibo_ObsChimp_2017_02_27_a_clip_20000_21000__f000700__chimpc0d9103a-7c0d-4fc6-a69c-a7efb9860ead",
      "video_filename": "Azibo_ObsChimp_2017_02_27_a_clip_20000_21000.mp4",
      "anchor_frame": "700",
      "timestamp_seconds": "28",
      "chimp_track_id": "c0d9103a-7c0d-4fc6-a69c-a7efb9860ead",
      "given_labels": [
        "embracing",
        "eating"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0041/review_clip.mp4",
      "anchor_image": "cases/case_0041/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0042",
      "sample_id": "Azibo_ObsChimp_2016_08_02_c_clip_26000_27000__f000810__chimp61300cd8-b8a7-4867-8a0e-da599cc58d77",
      "video_filename": "Azibo_ObsChimp_2016_08_02_c_clip_26000_27000.mp4",
      "anchor_frame": "810",
      "timestamp_seconds": "32.4",
      "chimp_track_id": "61300cd8-b8a7-4867-8a0e-da599cc58d77",
      "given_labels": [
        "manipulating object"
      ],
      "candidate_class": "manipulating object",
      "review_question": "Is the target chimp handling an inanimate object in a way that satisfies ChimpACT manipulating-object criteria, excluding the eating act?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0042/review_clip.mp4",
      "anchor_image": "cases/case_0042/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0043",
      "sample_id": "Azibo_ObsChimp_2018_06_26_a_clip_3000_4000__f000030__chimp542d9bc2-e909-437d-a7bc-422afbfac169",
      "video_filename": "Azibo_ObsChimp_2018_06_26_a_clip_3000_4000.mp4",
      "anchor_frame": "30",
      "timestamp_seconds": "1.2",
      "chimp_track_id": "542d9bc2-e909-437d-a7bc-422afbfac169",
      "given_labels": [
        "resting",
        "touching"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0043/review_clip.mp4",
      "anchor_image": "cases/case_0043/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0044",
      "sample_id": "Azibo_ObsChimp_2016_10_07_b_clip_2000_3000__f000250__chimpb74a48c2-28a0-47f5-a9ae-4f92f7fb7271",
      "video_filename": "Azibo_ObsChimp_2016_10_07_b_clip_2000_3000.mp4",
      "anchor_frame": "250",
      "timestamp_seconds": "10",
      "chimp_track_id": "b74a48c2-28a0-47f5-a9ae-4f92f7fb7271",
      "given_labels": [
        "nursing",
        "grooming"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0044/review_clip.mp4",
      "anchor_image": "cases/case_0044/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0045",
      "sample_id": "Azibo_ObsChimp_2016_08_04_a_clip_10000_11000__f000330__chimpa5bfee5d-af16-45a3-a42e-e3b721c0296e",
      "video_filename": "Azibo_ObsChimp_2016_08_04_a_clip_10000_11000.mp4",
      "anchor_frame": "330",
      "timestamp_seconds": "13.2",
      "chimp_track_id": "a5bfee5d-af16-45a3-a42e-e3b721c0296e",
      "given_labels": [
        "resting"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0045/review_clip.mp4",
      "anchor_image": "cases/case_0045/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0046",
      "sample_id": "Azibo_ObsChimp_2017_06_22_c_clip_37000_38000__f000310__chimp8bea0a21-cd09-4a56-be36-f20e5968e066",
      "video_filename": "Azibo_ObsChimp_2017_06_22_c_clip_37000_38000.mp4",
      "anchor_frame": "310",
      "timestamp_seconds": "6.2",
      "chimp_track_id": "8bea0a21-cd09-4a56-be36-f20e5968e066",
      "given_labels": [
        "resting",
        "grooming"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0046/review_clip.mp4",
      "anchor_image": "cases/case_0046/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0047",
      "sample_id": "Azibo_ObsChimp_2017_09_13_b_clip_3000_4000__f000590__chimpcadcccc7-27d5-4035-a3ba-148f2146014f",
      "video_filename": "Azibo_ObsChimp_2017_09_13_b_clip_3000_4000.mp4",
      "anchor_frame": "590",
      "timestamp_seconds": "11.8",
      "chimp_track_id": "cadcccc7-27d5-4035-a3ba-148f2146014f",
      "given_labels": [
        "moving",
        "manipulating object"
      ],
      "candidate_class": "manipulating object",
      "review_question": "Is the target chimp handling an inanimate object in a way that satisfies ChimpACT manipulating-object criteria, excluding the eating act?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0047/review_clip.mp4",
      "anchor_image": "cases/case_0047/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0048",
      "sample_id": "Azibo_ObsChimp_2015_11_25_d_clip_6000_7000__f000120__chimp18e5465d-dda2-4a28-90b0-26954ee65bc4",
      "video_filename": "Azibo_ObsChimp_2015_11_25_d_clip_6000_7000.mp4",
      "anchor_frame": "120",
      "timestamp_seconds": "4.8",
      "chimp_track_id": "18e5465d-dda2-4a28-90b0-26954ee65bc4",
      "given_labels": [
        "climbing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the target chimp perform horizontal travel in addition to/instead of vertical climbing at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0048/review_clip.mp4",
      "anchor_image": "cases/case_0048/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0049",
      "sample_id": "Azibo_ObsChimp_2017_09_13_b_clip_0_1000__f000570__chimp81e4c267-2935-47ae-b4fd-9b1e7862dc8b",
      "video_filename": "Azibo_ObsChimp_2017_09_13_b_clip_0_1000.mp4",
      "anchor_frame": "570",
      "timestamp_seconds": "11.4",
      "chimp_track_id": "81e4c267-2935-47ae-b4fd-9b1e7862dc8b",
      "given_labels": [
        "moving",
        "carrying"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0049/review_clip.mp4",
      "anchor_image": "cases/case_0049/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0050",
      "sample_id": "Azibo_ObsChimp_2017_05_27_b_clip_3000_4000__f000550__chimp9b9cc182-84dd-4c19-9188-4ceb73af0603",
      "video_filename": "Azibo_ObsChimp_2017_05_27_b_clip_3000_4000.mp4",
      "anchor_frame": "550",
      "timestamp_seconds": "22",
      "chimp_track_id": "9b9cc182-84dd-4c19-9188-4ceb73af0603",
      "given_labels": [
        "resting"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0050/review_clip.mp4",
      "anchor_image": "cases/case_0050/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0051",
      "sample_id": "Azibo_ObsChimp_2015_11_25_d_clip_6000_7000__f000040__chimp61c563a1-58b4-40bb-bc3a-6a1edc772bb6",
      "video_filename": "Azibo_ObsChimp_2015_11_25_d_clip_6000_7000.mp4",
      "anchor_frame": "40",
      "timestamp_seconds": "1.6",
      "chimp_track_id": "61c563a1-58b4-40bb-bc3a-6a1edc772bb6",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0051/review_clip.mp4",
      "anchor_image": "cases/case_0051/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0052",
      "sample_id": "Azibo_ObsChimp_2018_06_26_a_clip_4000_5000__f000780__chimp32a4baca-11e6-417c-9c77-df1e948aa63d",
      "video_filename": "Azibo_ObsChimp_2018_06_26_a_clip_4000_5000.mp4",
      "anchor_frame": "780",
      "timestamp_seconds": "31.2",
      "chimp_track_id": "32a4baca-11e6-417c-9c77-df1e948aa63d",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0052/review_clip.mp4",
      "anchor_image": "cases/case_0052/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0053",
      "sample_id": "Azibo_ObsChimp_2016_10_27_c_clip_8000_9000__f000510__chimp2f175af6-80ac-4ba8-8331-9511b6e55ca1",
      "video_filename": "Azibo_ObsChimp_2016_10_27_c_clip_8000_9000.mp4",
      "anchor_frame": "510",
      "timestamp_seconds": "20.4",
      "chimp_track_id": "2f175af6-80ac-4ba8-8331-9511b6e55ca1",
      "given_labels": [
        "playing"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0053/review_clip.mp4",
      "anchor_image": "cases/case_0053/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0054",
      "sample_id": "Azibo_ObsChimp_2017_06_14_c_clip_17000_18000__f000870__chimp7ed2a7e7-0642-4578-b7a3-5add39512229",
      "video_filename": "Azibo_ObsChimp_2017_06_14_c_clip_17000_18000.mp4",
      "anchor_frame": "870",
      "timestamp_seconds": "34.8",
      "chimp_track_id": "7ed2a7e7-0642-4578-b7a3-5add39512229",
      "given_labels": [
        "embracing",
        "grooming"
      ],
      "candidate_class": "embracing",
      "review_question": "Does the TARGET embrace another chimp with its arms, rather than merely touch, support or carry it?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0054/review_clip.mp4",
      "anchor_image": "cases/case_0054/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0055",
      "sample_id": "Azibo_ObsChimp_2016_05_29_d_clip_0_1000__f000170__chimp271e9e40-7214-46b8-b7ab-76b3980668b0",
      "video_filename": "Azibo_ObsChimp_2016_05_29_d_clip_0_1000.mp4",
      "anchor_frame": "170",
      "timestamp_seconds": "6.8",
      "chimp_track_id": "271e9e40-7214-46b8-b7ab-76b3980668b0",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0055/review_clip.mp4",
      "anchor_image": "cases/case_0055/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0056",
      "sample_id": "Azibo_ObsChimp_2017_05_27_b_clip_4000_5000__f000100__chimp05b29a02-b903-46a2-8d2b-2f17f3192c5d",
      "video_filename": "Azibo_ObsChimp_2017_05_27_b_clip_4000_5000.mp4",
      "anchor_frame": "100",
      "timestamp_seconds": "4",
      "chimp_track_id": "05b29a02-b903-46a2-8d2b-2f17f3192c5d",
      "given_labels": [
        "embracing"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0056/review_clip.mp4",
      "anchor_image": "cases/case_0056/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0057",
      "sample_id": "Azibo_ObsChimp_2017_05_27_b_clip_2000_3000__f000550__chimp3df9ae2f-adf8-417f-8c0e-a727225962e2",
      "video_filename": "Azibo_ObsChimp_2017_05_27_b_clip_2000_3000.mp4",
      "anchor_frame": "550",
      "timestamp_seconds": "22",
      "chimp_track_id": "3df9ae2f-adf8-417f-8c0e-a727225962e2",
      "given_labels": [
        "embracing",
        "climbing"
      ],
      "candidate_class": "carrying",
      "review_question": "Is this sustained transport for more than two steps, or an embrace/hugging interaction? Check the target role and temporal context.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0057/review_clip.mp4",
      "anchor_image": "cases/case_0057/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0058",
      "sample_id": "Azibo_ObsChimp_2016_08_15_b_clip_0_1000__f000750__chimpab5333fc-be4f-4c53-b80e-39cf928224ef",
      "video_filename": "Azibo_ObsChimp_2016_08_15_b_clip_0_1000.mp4",
      "anchor_frame": "750",
      "timestamp_seconds": "30",
      "chimp_track_id": "ab5333fc-be4f-4c53-b80e-39cf928224ef",
      "given_labels": [
        "solitary object playing",
        "moving",
        "manipulating object"
      ],
      "candidate_class": "manipulating object",
      "review_question": "Is the target chimp handling an inanimate object in a way that satisfies ChimpACT manipulating-object criteria, excluding the eating act?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0058/review_clip.mp4",
      "anchor_image": "cases/case_0058/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0059",
      "sample_id": "Azibo_ObsChimp_2015_11_26_a_clip_3000_4000__f000720__chimpa0f92441-b62f-4858-86fd-cff5c00b50c0",
      "video_filename": "Azibo_ObsChimp_2015_11_26_a_clip_3000_4000.mp4",
      "anchor_frame": "720",
      "timestamp_seconds": "28.8",
      "chimp_track_id": "a0f92441-b62f-4858-86fd-cff5c00b50c0",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0059/review_clip.mp4",
      "anchor_image": "cases/case_0059/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0060",
      "sample_id": "Azibo_ObsNatascha_2018_07_16_c_clip_0_1000__f000100__chimpbc6bf025-c3e3-4cb7-9845-27f39b75c6fa",
      "video_filename": "Azibo_ObsNatascha_2018_07_16_c_clip_0_1000.mp4",
      "anchor_frame": "100",
      "timestamp_seconds": "4",
      "chimp_track_id": "bc6bf025-c3e3-4cb7-9845-27f39b75c6fa",
      "given_labels": [
        "grooming"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0060/review_clip.mp4",
      "anchor_image": "cases/case_0060/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0061",
      "sample_id": "Azibo_ObsChimp_2017_05_27_b_clip_7000_8000__f000910__chimp9f4cc4c9-b0e3-484c-9a95-927f7cc4dce9",
      "video_filename": "Azibo_ObsChimp_2017_05_27_b_clip_7000_8000.mp4",
      "anchor_frame": "910",
      "timestamp_seconds": "36.4",
      "chimp_track_id": "9f4cc4c9-b0e3-484c-9a95-927f7cc4dce9",
      "given_labels": [
        "eating"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0061/review_clip.mp4",
      "anchor_image": "cases/case_0061/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0062",
      "sample_id": "Azibo_ObsChimp_2016_08_15_b_clip_8000_9000__f000890__chimpfc4a5f9f-4374-4b69-b5d8-8e50656539fc",
      "video_filename": "Azibo_ObsChimp_2016_08_15_b_clip_8000_9000.mp4",
      "anchor_frame": "890",
      "timestamp_seconds": "35.6",
      "chimp_track_id": "fc4a5f9f-4374-4b69-b5d8-8e50656539fc",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0062/review_clip.mp4",
      "anchor_image": "cases/case_0062/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0063",
      "sample_id": "Azibo_ObsChimp_2018_06_26_a_clip_7000_8000__f000240__chimpac6f10d5-d37b-4a83-95df-00ecde6ffc07",
      "video_filename": "Azibo_ObsChimp_2018_06_26_a_clip_7000_8000.mp4",
      "anchor_frame": "240",
      "timestamp_seconds": "9.6",
      "chimp_track_id": "ac6f10d5-d37b-4a83-95df-00ecde6ffc07",
      "given_labels": [
        "moving",
        "manipulating object"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0063/review_clip.mp4",
      "anchor_image": "cases/case_0063/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0064",
      "sample_id": "Azibo_ObsChimp_2017_06_14_c_clip_1000_2000__f000200__chimpf058f402-6d51-47bb-aaee-db6040f08e45",
      "video_filename": "Azibo_ObsChimp_2017_06_14_c_clip_1000_2000.mp4",
      "anchor_frame": "200",
      "timestamp_seconds": "8",
      "chimp_track_id": "f058f402-6d51-47bb-aaee-db6040f08e45",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the target chimp perform vertical climbing in addition to/instead of horizontal travel at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0064/review_clip.mp4",
      "anchor_image": "cases/case_0064/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0065",
      "sample_id": "Azibo_ObsChimp_2016_05_29_d_clip_0_1000__f000180__chimp0504ea23-4b72-442d-8244-54b4337d6e2e",
      "video_filename": "Azibo_ObsChimp_2016_05_29_d_clip_0_1000.mp4",
      "anchor_frame": "180",
      "timestamp_seconds": "7.2",
      "chimp_track_id": "0504ea23-4b72-442d-8244-54b4337d6e2e",
      "given_labels": [
        "resting",
        "touching"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0065/review_clip.mp4",
      "anchor_image": "cases/case_0065/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0066",
      "sample_id": "Azibo_ObsChimp_2016_08_04_a_clip_10000_11000__f000760__chimpa5bfee5d-af16-45a3-a42e-e3b721c0296e",
      "video_filename": "Azibo_ObsChimp_2016_08_04_a_clip_10000_11000.mp4",
      "anchor_frame": "760",
      "timestamp_seconds": "30.4",
      "chimp_track_id": "a5bfee5d-af16-45a3-a42e-e3b721c0296e",
      "given_labels": [
        "solitary object playing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the TARGET perform self-initiated horizontal travel at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0066/review_clip.mp4",
      "anchor_image": "cases/case_0066/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0067",
      "sample_id": "Azibo_ObsChimp_2016_08_04_a_clip_2000_3000__f000630__chimp3bcceec7-1a81-463a-9256-37fd6c0e4789",
      "video_filename": "Azibo_ObsChimp_2016_08_04_a_clip_2000_3000.mp4",
      "anchor_frame": "630",
      "timestamp_seconds": "25.2",
      "chimp_track_id": "3bcceec7-1a81-463a-9256-37fd6c0e4789",
      "given_labels": [
        "embracing"
      ],
      "candidate_class": "grooming",
      "review_question": "Does the target chimp perform grooming, and is its giver/receiver role consistent with the candidate class?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0067/review_clip.mp4",
      "anchor_image": "cases/case_0067/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0068",
      "sample_id": "Azibo_ObsChimp_2017_06_22_c_clip_0_1000__f000260__chimpec860b6b-b94e-4a0e-ba08-1ea40dea1099",
      "video_filename": "Azibo_ObsChimp_2017_06_22_c_clip_0_1000.mp4",
      "anchor_frame": "260",
      "timestamp_seconds": "5.2",
      "chimp_track_id": "ec860b6b-b94e-4a0e-ba08-1ea40dea1099",
      "given_labels": [
        "climbing"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0068/review_clip.mp4",
      "anchor_image": "cases/case_0068/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0069",
      "sample_id": "Azibo_ObsChimp_2017_06_23_a_clip_16000_17000__f000900__chimpb4093de8-3b02-448e-844c-9394e33dd2d0",
      "video_filename": "Azibo_ObsChimp_2017_06_23_a_clip_16000_17000.mp4",
      "anchor_frame": "900",
      "timestamp_seconds": "18",
      "chimp_track_id": "b4093de8-3b02-448e-844c-9394e33dd2d0",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0069/review_clip.mp4",
      "anchor_image": "cases/case_0069/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0070",
      "sample_id": "Azibo_ObsChimp_2016_05_29_d_clip_9000_10000__f000600__chimpee0c7467-d736-4c12-9386-49203182b154",
      "video_filename": "Azibo_ObsChimp_2016_05_29_d_clip_9000_10000.mp4",
      "anchor_frame": "600",
      "timestamp_seconds": "24",
      "chimp_track_id": "ee0c7467-d736-4c12-9386-49203182b154",
      "given_labels": [
        "touching",
        "resting"
      ],
      "candidate_class": "sleeping",
      "review_question": "Does the target behaviour satisfy sleeping, resting, both under the observed annotation convention, or is the coding relationship uncertain? Do not assume label inheritance.",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0070/review_clip.mp4",
      "anchor_image": "cases/case_0070/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0071",
      "sample_id": "Azibo_ObsChimp_2017_09_04_a_clip_3000_4000__f000300__chimp730a05b0-879b-4516-81ad-d02f92406d5a",
      "video_filename": "Azibo_ObsChimp_2017_09_04_a_clip_3000_4000.mp4",
      "anchor_frame": "300",
      "timestamp_seconds": "12",
      "chimp_track_id": "730a05b0-879b-4516-81ad-d02f92406d5a",
      "given_labels": [
        "climbing"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0071/review_clip.mp4",
      "anchor_image": "cases/case_0071/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0072",
      "sample_id": "Azibo_ObsChimp_2016_08_15_b_clip_8000_9000__f000980__chimp66425914-4acd-4789-b938-1af90e0ed028",
      "video_filename": "Azibo_ObsChimp_2016_08_15_b_clip_8000_9000.mp4",
      "anchor_frame": "980",
      "timestamp_seconds": "39.2",
      "chimp_track_id": "66425914-4acd-4789-b938-1af90e0ed028",
      "given_labels": [
        "solitary object playing",
        "touching"
      ],
      "candidate_class": "climbing",
      "review_question": "Does the TARGET perform vertical travel up or down a structure at the anchor time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0072/review_clip.mp4",
      "anchor_image": "cases/case_0072/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0073",
      "sample_id": "Azibo_ObsChimp_2016_10_27_c_clip_6000_7000__f000210__chimpa993843e-e27c-4bd0-867a-5377a58e6804",
      "video_filename": "Azibo_ObsChimp_2016_10_27_c_clip_6000_7000.mp4",
      "anchor_frame": "210",
      "timestamp_seconds": "8.4",
      "chimp_track_id": "a993843e-e27c-4bd0-867a-5377a58e6804",
      "given_labels": [
        "solitary object playing",
        "climbing"
      ],
      "candidate_class": "being carried",
      "review_question": "Is the TARGET the passenger being transported on another chimp for more than two steps, rather than the carrier?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0073/review_clip.mp4",
      "anchor_image": "cases/case_0073/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0074",
      "sample_id": "Azibo_ObsChimp_2017_06_22_c_clip_2000_3000__f000510__chimp9ed2e448-f0ca-421f-a8ca-78517c18a92e",
      "video_filename": "Azibo_ObsChimp_2017_06_22_c_clip_2000_3000.mp4",
      "anchor_frame": "510",
      "timestamp_seconds": "10.2",
      "chimp_track_id": "9ed2e448-f0ca-421f-a8ca-78517c18a92e",
      "given_labels": [
        "moving"
      ],
      "candidate_class": "carrying",
      "review_question": "Is the target chimp transporting another chimp on its body for more than two steps while travelling horizontally?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0074/review_clip.mp4",
      "anchor_image": "cases/case_0074/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    },
    {
      "review_id": "case_0075",
      "sample_id": "Azibo_ObsChimp_2017_09_04_a_clip_1000_2000__f000670__chimp9738a81a-5d11-40b9-bba7-2b5feaf24595",
      "video_filename": "Azibo_ObsChimp_2017_09_04_a_clip_1000_2000.mp4",
      "anchor_frame": "670",
      "timestamp_seconds": "26.8",
      "chimp_track_id": "9738a81a-5d11-40b9-bba7-2b5feaf24595",
      "given_labels": [
        "climbing"
      ],
      "candidate_class": "moving",
      "review_question": "Does the target chimp perform horizontal travel in addition to/instead of vertical climbing at this time?",
      "bbox_temporal_coverage": "ANNOTATED_FRAMES_ONLY",
      "review_clip": "cases/case_0075/review_clip.mp4",
      "anchor_image": "cases/case_0075/anchor_frame.jpg",
      "reviewer_decision": "",
      "reviewer_name": "",
      "reviewer_reason": "",
      "reviewer_notes": ""
    }
  ],
  "definitions": {
    "moving": {
      "official_definition": "Self-initiated horizontal travel.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Horizontal self-travel.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "climbing": {
      "official_definition": "Self-initiated vertical travel.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Vertical self-travel.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "resting": {
      "official_definition": "Staying stationary.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Stationary posture.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "sleeping": {
      "official_definition": "Rest with closed eyes.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Eyes closed while resting.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "solitary object playing": {
      "official_definition": "Non-social, non-purposeful object exploration.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Object exploration; non-social; non-goal-directed.",
      "explicit_exclusion_rules": "Non-social and non-goal-directed criteria."
    },
    "eating": {
      "official_definition": "Food processing or consumption.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Food consumption/processing.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "manipulating object": {
      "official_definition": "Inanimate-object handling except eating.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Physical inanimate-object interaction by hands, feet or mouth; excludes eating.",
      "explicit_exclusion_rules": "Eating excluded for the coded act."
    },
    "grooming": {
      "official_definition": "Cleaning another chimp.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Provider cleans another chimp.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "being groomed": {
      "official_definition": "Receiving cleaning.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Recipient receives cleaning.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "embracing": {
      "official_definition": "Arm-based hug, distinct from transport.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Embrace using arms.",
      "explicit_exclusion_rules": "Do not confuse the coded embrace with carrying."
    },
    "carrying": {
      "official_definition": "Transporting another chimp beyond two steps.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Carrier role; transport >2 steps; usual ages are examples, not requirements.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "being carried": {
      "official_definition": "Receiving such transport.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Passenger role; transport >2 steps; usual ages are examples, not requirements.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "nursing": {
      "official_definition": "Female breastfeeding a young chimp with nipple contact.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Female provider; infant/juvenile recipient; nipple contact.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "playing": {
      "official_definition": "Friendly, teasing or mock-fighting social contact.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Friendly/teasing/mock-fighting physical interaction with another individual.",
      "explicit_exclusion_rules": "No additional pairwise exclusion stated; do not infer one."
    },
    "touching": {
      "official_definition": "Bodily contact outside the other social categories.",
      "source_url": "https://arxiv.org/html/2310.16447v1#A1.T1",
      "explicit_inclusion_rules": "Body contact with another chimp, outside prior social categories.",
      "explicit_exclusion_rules": "Residual: contact must not fit the preceding social categories."
    }
  }
};

