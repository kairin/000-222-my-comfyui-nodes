# Source index, 2026-12-14

Locate each branch with `git worktree list` and resolve paths from its checkout root. All three feature directories are untracked. A base revision or a hash alone cannot restore the files. Preserve those working copies. The SHA-256 inventory covers source specifications and supporting files. For implementation locations and acceptance see [workstreams](workstreams.md). Prefix each identifier with its feature number. If a fingerprint changes, review the affected delta before reusing evidence.

The master pointer moved from 007 to 011. Source selectors for 008 and 009 were already correct. The 010 selector and all three source agent guides still named 007 and now refer to their own features. Historical 006 and 007 references remain intact. The survey and two Ideogram branches have no separate 008–010 directories.

## 20261213-193306-auto-remove-replace

Base `2098873cd7049e9534ad4e1faa58006c9e007771`

Checked in source — none

Open in source — T001 T002 T003 T004 T005 T006 T007 T008 T009 T010 T011 T012 T013 T014 T015 T016 T017 T018 T019 T020 T021 T022 T023 T024 T025 T026 T027 T028 T029 T030 T031 T032 T033 T034 T035 T036 T037 T038 T039 T040 T041 T042 T043 T044 T045 T046 T047 T048 T049

```text
0f44e0c7eb4c41b5c0006cc72cb44e4d8b2073c03778b4ef866a33833cea9f5a  specs/008-auto-remove-replace/adversarial-review.md
5baba12cce3c983cfbfedc7b2208fa53208b25264f0f49379bad21fd72a2f258  specs/008-auto-remove-replace/checklists/requirements.md
a444ddf134f28b2be7c0d5a2fd7e207551bad415043e5bca5c58b72502e08aba  specs/008-auto-remove-replace/contracts/planner-plan.md
7e8a4058d78e8c984131f68fabffa5378464be0f1987616e2499ee7265e7cb66  specs/008-auto-remove-replace/contracts/tools.md
5dd9613310d6bbf181def90255af71e0725fa0819466fd904a43fb80b5b3b2de  specs/008-auto-remove-replace/contracts/workflow-interface.md
6d8dd0ca8df1b3e6d056d3724eee54db6585523efa66ea5f0032ea6023fdfc88  specs/008-auto-remove-replace/data-model.md
ae2e4ed61d27575ad9f590f1c7b55bb3e9342c702f51dc5ad10bd21ab5a8fb50  specs/008-auto-remove-replace/plan.md
e8b2c8875e4257330d14979341535770acff4a69f8bea8a038df5539f320fd4d  specs/008-auto-remove-replace/quickstart.md
275b0e3ff0bbe52b621b9880ddd221b8baedec287935bf5bf8cc72e399e5675f  specs/008-auto-remove-replace/research.md
4b374513b73c3d5f35dcf9460888e233f8639deefaa1b47b4e1c28bf5de1971a  specs/008-auto-remove-replace/spec.md
fb5fe9920186ed3bc997a38c6b76e01406b4940dc2d92993c844b260ca2e42c8  specs/008-auto-remove-replace/tasks.md
b356b3248228d581172c8c71163cf129651c72389a777cf2258474e16dc90c44  specs/008-auto-remove-replace/v1-baseline/README.md
d8fb46b83483bcd96c61050e0413f54a100c9c42a709cd978f7cd812ef6fb19e  specs/008-auto-remove-replace/v1-baseline/build.py
33f731c84e5abcc551248a0d375411cfe2f3f095e9d4439ff7de36221509eff4  specs/008-auto-remove-replace/v1-baseline/spec.py
1a8de550b88e50129846a3b45f816aef5e845273671071b57f79e6e54a598b70  specs/008-auto-remove-replace/v1-baseline/sysdesc.txt
4fed2f3c1297627f1725497032c083afa542693db55c5aed8272144edc40e545  specs/008-auto-remove-replace/v1-baseline/sysprompt.txt
```

## 20261213-201643-native-node-migration

Base `67ba413c972d96652c2057fb4959b635ee00b03c`

Checked in source — T001 T002 T003 T004 T005 T006 T007 T008 T009 T010 T011 T012 T013 T014 T083 T084

Open in source — T015 T016 T017 T018 T019 T020 T021 T022 T023 T024 T025 T026 T027 T028 T029 T030 T031 T032 T033 T034 T035 T036 T037 T038 T039 T040 T041 T042 T043 T044 T045 T046 T047 T048 T049 T050 T051 T052 T053 T054 T055 T056 T057 T058 T059 T060 T061 T062 T063 T064 T065 T066 T067 T068 T069 T070 T071 T072 T073 T074 T075 T076 T077 T078 T079 T080 T081 T082 T085 T086 T087 T088 T089 T090

```text
d2cf5628e0d67b82882b99eb610e10a6a55571659c96d0e708ddff996c012acb  specs/009-native-node-migration/checklists/requirements.md
a1e57af9f3d60784dca0ca40dbcaacfe92c086aeed98dee52e7d0fb56e415a3e  specs/009-native-node-migration/contracts/cli.md
3f8684edeafdb55b432b2e6d40c141054484b61e9c36ea5648e6e36046daf0e8  specs/009-native-node-migration/contracts/replacement-record.schema.json
ffd15aa981b537756de472147ed93a9fe61a1eb70d710e0409591287f56c8b29  specs/009-native-node-migration/data-model.md
f8c9b7fe842d9956142106e9ba01c31485ecae6336e580623d177993476b5c66  specs/009-native-node-migration/plan.md
78fa04eff184279d2b76cfaface43c9aee4a035e7419f467a8554b6203d8a489  specs/009-native-node-migration/quickstart.md
a1093704ce5879df2cbc8798c1360273d10089a3586bc6f3eec8bfa27d59253a  specs/009-native-node-migration/research.md
a8a1f732b0ef854b6205f1f7c3e916be6b820f5e774c7015a3ae788766005386  specs/009-native-node-migration/spec.md
c3c699dd24ab6926d7b6dccf6621892950dff2a80206797e2dda0c74defe0c7c  specs/009-native-node-migration/tasks.md
```

## 20261214-001504-distributed-encoding

Base `75998b003d027f471adaf8970223614742d0df09`

Checked in source — T001 T003 T004 T005 T006 T007 T008 T010 T011 T013 T015 T016 T017 T024 T025 T026 T028 T033

Open in source — T002 T009 T012 T014 T018 T019 T020 T021 T022 T023 T027 T029 T030 T031 T032 T034

```text
d8575ef112e8e40d57d18cdeb397d55a9cf209c432effff58cdddc6e99b6fd22  specs/010-distributed-encoding/character-batch.md
361c193aa15cc1134b32be08945e7c98970c6a8cdbe59b4948b8aabde5401c6d  specs/010-distributed-encoding/checks.md
3c57d5c6fbaf95c51896cac37b59a4fc195fb0baa0a7d6e11edf63c6ddef2856  specs/010-distributed-encoding/contracts.md
bf43f1dcbb0352540aae577e78042de9c676c96fc713296806f49ea74cc4954b  specs/010-distributed-encoding/gpu-evaluation.md
19467b6fca78053621357ccc671c56b2e7c8f22ed81f116c1724a0d89d31c63d  specs/010-distributed-encoding/plan.md
f4f6b91e4385f2d50cc97c305386446aa7bf52d3862c6fa4f6ab6b50d3aaee0d  specs/010-distributed-encoding/spec.md
6a2f6aa971b5995d7ff1d9180569a5be26dbabd433500d833fc1807ed09690c0  specs/010-distributed-encoding/tasks.md
```
