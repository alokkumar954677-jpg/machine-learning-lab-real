# Security Specification — ALS AI Certificates & Learner Progress

## 1. Data Invariants
1. **Owner Integrity**: Every `CertificateRecord` and `LearnerProgress` document is bound to `request.auth.uid` via `ownerUid` (and path `{userId}` for `learnerProgress`). No user can create, alter, or impersonate another user's records.
2. **Demo vs Official Separation**:
   - `demo` certificates MUST carry `verificationStatus == 'DEMO – NOT OFFICIALLY VERIFIED'` and `completionPct >= 60`.
   - `official` certificates MUST carry `verificationStatus == 'OFFICIALLY VERIFIED'`, `completionPct == 100`, and `scorePct >= 90`.
   - Once issued, `certificateType`, `verificationStatus`, `certificateId`, `ownerUid`, `trackId`, `scorePct`, `completionPct`, `checksum`, and `createdAt` are immutable.
3. **No PII Exposure on Public Verification**: `certificates/{certificateId}` contains zero email addresses, phone numbers, or account credentials, allowing single-document `get` verification by exact `certificateId` without permitting `list` scraping of other users' certificates.
4. **Verified Auth & Strict Key/Type/Size Enforcement**: Every write requires `request.auth != null && request.auth.token.email_verified == true`, exact key allowlisting (`hasAll` + `hasOnly`), string bounds, array bounds, and server timestamp (`request.time`).

## 2. Adversarial Payloads Blocked (Dirty Dozen)
1. Unauthenticated write to `/certificates/ALS-AI-ML-2026-DEMO-001` -> `PERMISSION_DENIED`
2. Unverified email auth write (`email_verified: false`) -> `PERMISSION_DENIED`
3. Spoofed `ownerUid` != `request.auth.uid` -> `PERMISSION_DENIED`
4. Official status claimed with `scorePct: 75` (< 90) -> `PERMISSION_DENIED`
5. Demo certificate attempting `verificationStatus: 'OFFICIALLY VERIFIED'` -> `PERMISSION_DENIED`
6. Official certificate claiming `completionPct: 60` (< 100) -> `PERMISSION_DENIED`
7. Shadow ghost field `adminApproved: true` injected on create -> `PERMISSION_DENIED`
8. Mutating `certificateType` from `'demo'` to `'official'` on update -> `PERMISSION_DENIED`
9. Malformed/oversized document ID (>128 chars or invalid chars) -> `PERMISSION_DENIED`
10. Spoofed client timestamp `createdAt` != `request.time` -> `PERMISSION_DENIED`
11. Unauthenticated `list` scraping on `/certificates` -> `PERMISSION_DENIED`
12. Reading/writing another user's `/learnerProgress/{otherUid}` -> `PERMISSION_DENIED`
