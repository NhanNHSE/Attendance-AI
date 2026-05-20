# 🧠 iCare AI Attendance System — Skill Guide

> **Mục đích**: Hướng dẫn sử dụng các AI Agent Skills phù hợp cho từng phần của dự án iCare.
> **Cập nhật**: 2026-05-08
> **Dự án**: Hệ thống điểm danh đại biểu bằng AI (FastAPI + React + DeepStream)

---

## Mục lục

1. [Tổng quan kiến trúc](#1-tổng-quan-kiến-trúc)
2. [Skills cho Backend (FastAPI)](#2-skills-cho-backend-fastapi)
3. [Skills cho Frontend (React + MUI)](#3-skills-cho-frontend-react--mui)
4. [Skills cho AI Edge (DeepStream)](#4-skills-cho-ai-edge-deepstream)
5. [Skills cho Infrastructure & DevOps](#5-skills-cho-infrastructure--devops)
6. [Skills cho Security](#6-skills-cho-security)
7. [Skills cho Testing & Quality](#7-skills-cho-testing--quality)
8. [Skills Cross-cutting (dùng chung)](#8-skills-cross-cutting-dùng-chung)
9. [Thứ tự sử dụng đề xuất](#9-thứ-tự-sử-dụng-đề-xuất)

---

## 1. Tổng quan kiến trúc

```
iCare/
├── icare/              ← Backend: FastAPI + SQLAlchemy + Redis + MinIO
├── ICARE_FE/           ← Frontend: React 18 + MUI 6 + Zustand + Socket.IO
├── icare_ai_edge/      ← AI Edge: DeepStream + YOLO + Qdrant (Jetson AGX Xavier)
└── .agent/skills/      ← File này
```

**Tech Stack chi tiết**:
- **Backend**: FastAPI 0.103, Pydantic 2.4, SQLAlchemy 2.0 (async), Alembic, PostgreSQL 15, Redis 7, MinIO, Azure OpenAI
- **Frontend**: React 18.3, TypeScript 4.9, MUI 6.4, Zustand 5, React Router 6, Recharts, Socket.IO Client, Axios
- **AI Edge**: Python, DeepStream SDK, YOLOv11, InsightFace, Qdrant Vector DB
- **Infra**: Docker Compose, Nginx

---

## 2. Skills cho Backend (FastAPI)

### 2.1 `fastapi-pro`

| | |
|---|---|
| **Tại sao** | Backend iCare dùng FastAPI nhưng chưa tận dụng hết best practices: thiếu dependency injection nâng cao, thiếu middleware chain chuẩn, router chưa tổ chức theo feature. Skill này cung cấp production-ready patterns cho FastAPI. |
| **Dùng khi** | Refactor API routers, tổ chức lại dependency injection, thêm middleware (logging, timing, rate limiting), cải thiện async patterns. |
| **Cách dùng** | Khi cần refactor một router hoặc service, yêu cầu agent đọc skill này trước khi thực hiện. Ví dụ: _"Đọc skill fastapi-pro, sau đó refactor `api/routers/meetings.py` theo best practices"_. |
| **Kết quả** | Routers mỏng (thin controllers), services chứa business logic, proper async/await patterns, structured response models, middleware pipeline chuẩn. |

**Áp dụng cụ thể cho iCare**:
- Refactor `main.py` — tách CORS config, middleware, router registration thành modules
- Chuẩn hóa dependency injection trong `api/deps.py`
- Tổ chức routers theo feature-based structure

---

### 2.2 `pydantic-models-py`

| | |
|---|---|
| **Tại sao** | iCare đã dùng Pydantic schemas nhưng chưa theo multi-model pattern (tách Create/Update/Response/Internal). Một số schema quá lớn (meeting_schema.py 6.3KB) và thiếu reusable base classes. |
| **Dùng khi** | Tạo mới hoặc refactor Pydantic schemas cho API contracts. |
| **Cách dùng** | _"Đọc skill pydantic-models-py, sau đó redesign schemas cho module Meeting"_. |
| **Kết quả** | Clean API contracts với tách biệt rõ ràng: `MeetingCreate` (input), `MeetingUpdate` (partial update), `MeetingResponse` (output), `MeetingInternal` (service layer). Giảm data leaking, tăng type safety. |

**Áp dụng cụ thể cho iCare**:
- Refactor `schemas/meeting_schema.py` — hiện chứa quá nhiều models lẫn lộn
- Tách `MeetingDashboardDetailResponse` thành composition pattern
- Thêm base schema class cho pagination response

---

### 2.3 `database-design`

| | |
|---|---|
| **Tại sao** | Database hiện tại có vấn đề: thiếu indexes quan trọng (composite index trên `attendance_log(meeting_id, delegate_id)`), soft delete không nhất quán (`deleted_at` tồn tại nhưng code thực hiện hard delete), duplicate `VN_TZ` definition. |
| **Dùng khi** | Redesign schema, thêm indexes, tối ưu query, planning migrations. |
| **Cách dùng** | _"Dùng skill database-design để review và tối ưu database schema của iCare, đặc biệt là indexes và soft delete strategy"_. |
| **Kết quả** | Schema tối ưu với proper indexes, consistent soft delete, query performance cải thiện đáng kể cho dashboard queries. |

**Áp dụng cụ thể cho iCare**:
- Thêm composite index `(meeting_id, delegate_id)` cho `attendance_logs` và `meeting_attendees`
- Quyết định soft delete vs hard delete và implement nhất quán
- Review relationship loading strategies (selectinload vs joinedload)

---

### 2.4 `api-patterns`

| | |
|---|---|
| **Tại sao** | API hiện tại thiếu consistency: một số endpoint trả `{"items": [], "total": 0}`, một số trả raw list. Pagination pattern không chuẩn hóa. Error response format đã tốt nhưng success response chưa đồng nhất. |
| **Dùng khi** | Chuẩn hóa API response format, thiết kế pagination, versioning strategy. |
| **Cách dùng** | _"Đọc skill api-patterns, sau đó chuẩn hóa tất cả API responses trong iCare theo một format thống nhất"_. |
| **Kết quả** | Consistent API contract: standardized pagination (`cursor-based` hoặc `offset-based`), uniform error format, proper HTTP status codes, API versioning strategy. |

**Áp dụng cụ thể cho iCare**:
- Tạo `schemas/base.py` với `PaginatedResponse[T]` generic
- Chuẩn hóa tất cả list endpoints trả về cùng format
- Thêm `links` (HATEOAS) cho navigation nếu cần

---

### 2.5 `backend-architect`

| | |
|---|---|
| **Tại sao** | Backend hiện tại là modular monolith nhưng thiếu layering rõ ràng. Services query DB trực tiếp (thiếu Repository pattern), God Service `meeting_service.py` 842 dòng chứa mọi thứ. Cần redesign layer architecture. |
| **Dùng khi** | Thiết kế kiến trúc backend tổng thể, tách layers, define service boundaries. |
| **Cách dùng** | _"Dùng skill backend-architect để thiết kế Clean Architecture cho backend iCare: Router → Service → Repository → Model"_. |
| **Kết quả** | Kiến trúc 4 layers rõ ràng, services chỉ chứa business logic, repositories handle data access, dễ test và maintain. |

**Áp dụng cụ thể cho iCare**:
```
icare/
├── api/routers/          ← Thin controllers (HTTP handling only)
├── services/             ← Business logic (no DB queries)
├── repositories/         ← Data access (SQLAlchemy queries)  ← MỚI
├── db/models/            ← SQLAlchemy models
├── schemas/              ← Pydantic schemas
└── core/                 ← Config, security, utils
```

---

### 2.6 `database`

| | |
|---|---|
| **Tại sao** | Dự án dùng Alembic cho migrations nhưng cần review migration strategy, query optimization, và connection pooling configuration. |
| **Dùng khi** | Tạo migrations, tối ưu slow queries, configure connection pools. |
| **Cách dùng** | _"Dùng skill database để tối ưu SQLAlchemy query trong `get_meeting_dashboard_detail()` — hiện đang chạy 3 queries song song"_. |
| **Kết quả** | Optimized queries, proper migration strategy, connection pool tuning cho production load. |

---

## 3. Skills cho Frontend (React + MUI)

### 3.1 `react-patterns`

| | |
|---|---|
| **Tại sao** | Frontend có vấn đề nghiêm trọng: pages monolithic (Login.tsx 14KB, Delegate.tsx 13KB), dual state management (Zustand + Context), thiếu custom hooks cho data fetching. Cần modern React patterns. |
| **Dùng khi** | Refactor components, tạo custom hooks, tổ chức component hierarchy. |
| **Cách dùng** | _"Đọc skill react-patterns, sau đó refactor `pages/Meeting.tsx` thành feature-based components"_. |
| **Kết quả** | Components nhỏ, reusable, dễ test. Custom hooks tách biệt logic khỏi UI. Composition pattern thay vì prop drilling. |

**Áp dụng cụ thể cho iCare**:
- Tách `Meeting.tsx` (11KB) → `MeetingList`, `MeetingFilters`, `MeetingDetail`, `useMeetingData`
- Tách `Delegate.tsx` (13KB) → `DelegateTable`, `DelegateForm`, `DelegateSearch`
- Tạo shared hooks: `useApiQuery`, `usePagination`, `useFormValidation`

---

### 3.2 `zustand-store-ts`

| | |
|---|---|
| **Tại sao** | Zustand đã installed nhưng gần như không được dùng — chỉ có `useAppStore` với 1 field (`isDarkMode`). Auth state nằm trong React Context. Cần migration strategy thống nhất. |
| **Dùng khi** | Tạo hoặc refactor Zustand stores với TypeScript types và middleware. |
| **Cách dùng** | _"Đọc skill zustand-store-ts, sau đó migrate AuthContext sang Zustand store và tạo stores cho meeting, delegate data"_. |
| **Kết quả** | Consistent state management: `useAuthStore`, `useMeetingStore`, `useDelegateStore` với proper TypeScript types, persist middleware cho auth, devtools cho debugging. |

**Áp dụng cụ thể cho iCare**:
```typescript
// Kết quả mong đợi
store/
├── useAuthStore.ts      // Auth state + token management
├── useAppStore.ts       // Theme, sidebar, global UI state
├── useMeetingStore.ts   // Meeting list + filters cache
└── useDelegateStore.ts  // Delegate search + selection state
```

---

### 3.3 `frontend-design`

| | |
|---|---|
| **Tại sao** | iCare là ứng dụng nội bộ nhưng vẫn cần UX tốt. Hiện tại thiếu: loading states nhất quán, error boundaries, responsive design, accessibility. MUI theming chưa khai thác hết. |
| **Dùng khi** | Cải thiện UI/UX, thiết kế design system, responsive layout. |
| **Cách dùng** | _"Dùng skill frontend-design để review và cải thiện UX cho trang Dashboard và Meeting detail"_. |
| **Kết quả** | Design system nhất quán, smooth transitions, proper loading/error/empty states, responsive cho tablet (phòng họp thường dùng tablet). |

**Áp dụng cụ thể cho iCare**:
- Tạo `theme.ts` mở rộng với custom palette, typography, component overrides
- Tạo shared UI components: `LoadingOverlay`, `EmptyState`, `ErrorFallback`
- Dashboard responsive cho tablet landscape mode

---

### 3.4 `react-component-performance`

| | |
|---|---|
| **Tại sao** | Trang Dashboard với real-time Socket.IO updates có thể gây unnecessary re-renders. Meeting list với nhiều attendees cần virtualization. Camera stream page cần optimize. |
| **Dùng khi** | Diagnose slow renders, optimize re-renders, implement virtualization. |
| **Cách dùng** | _"Dùng skill react-component-performance để diagnose và fix performance issues trên trang Dashboard khi có real-time attendance updates"_. |
| **Kết quả** | Memoized components, optimized Socket.IO event handling, virtual scrolling cho danh sách dài, smooth 60fps UI. |

---

### 3.5 `design-spells`

| | |
|---|---|
| **Tại sao** | iCare dashboard hiển thị real-time attendance — cần micro-animations để thu hút sự chú ý khi delegate check-in, số liệu thay đổi. Hiện tại UI tĩnh, thiếu "sự sống". |
| **Dùng khi** | Thêm micro-animations, hover effects, transition states. |
| **Cách dùng** | _"Dùng skill design-spells để thêm animations cho attendance counter trên Dashboard khi có delegate mới check-in"_. |
| **Kết quả** | Counter animate khi tăng, card highlight khi delegate mới check-in, smooth page transitions, skeleton loading. |

---

## 4. Skills cho AI Edge (DeepStream)

### 4.1 `docker-expert`

| | |
|---|---|
| **Tại sao** | AI Edge chạy trên Jetson AGX Xavier với DeepStream container. Dockerfile cần tối ưu cho ARM64, multi-stage build, GPU access. Docker Compose cho development vs production khác nhau. |
| **Dùng khi** | Tối ưu Dockerfile, multi-stage builds, GPU container configuration. |
| **Cách dùng** | _"Đọc skill docker-expert, sau đó tối ưu `icare_ai_edge/docker/Dockerfile.deepstream` cho production deployment trên Jetson"_. |
| **Kết quả** | Dockerfile tối ưu: smaller image size, faster builds, proper layer caching, GPU runtime configuration. |

---

### 4.2 `debugger` / `systematic-debugging`

| | |
|---|---|
| **Tại sao** | AI Edge có nhiều integration points phức tạp: DeepStream pipeline → Redis Stream → Backend. Khi có lỗi, cần debug systematic qua nhiều services. |
| **Dùng khi** | Debug runtime errors, pipeline failures, integration issues. |
| **Cách dùng** | _"Dùng skill systematic-debugging để trace lỗi từ camera stream qua DeepStream pipeline đến Redis consumer"_. |
| **Kết quả** | Root cause analysis có hệ thống, trace log across services, fix targeted thay vì guess-and-check. |

---

## 5. Skills cho Infrastructure & DevOps

### 5.1 `docker-expert`

| | |
|---|---|
| **Tại sao** | Docker Compose hiện tại tốt nhưng cần: tách dev/prod configs, optimize build context, add resource limits, proper logging driver. |
| **Dùng khi** | Refactor docker-compose, tối ưu builds, production deployment. |
| **Cách dùng** | _"Dùng skill docker-expert để tạo `docker-compose.prod.yml` với resource limits, log rotation, và restart policies"_. |
| **Kết quả** | Production-ready Docker setup: `docker-compose.yml` (dev) + `docker-compose.prod.yml` (production), proper volumes, logging, resource management. |

**Áp dụng cụ thể cho iCare**:
- Tách `docker-compose.yml` (dev) và `docker-compose.prod.yml`
- Thêm resource limits cho mỗi service
- Configure log rotation
- Add Nginx reverse proxy container

---

### 5.2 `architect-review`

| | |
|---|---|
| **Tại sao** | Trước mỗi major change, cần đánh giá architectural impact. Skill này đã được dùng để tạo bản review ban đầu trong file `architect_review.md`. |
| **Dùng khi** | Review major design decisions, evaluate trade-offs, assess scalability. |
| **Cách dùng** | _"Dùng skill architect-review để đánh giá impact của việc tách meeting_service thành microservice riêng"_. |
| **Kết quả** | Architecture Decision Record (ADR) với pros/cons, risk assessment, migration plan. |

---

## 6. Skills cho Security

### 6.1 `security-auditor`

| | |
|---|---|
| **Tại sao** | Architecture review đã phát hiện nhiều vấn đề bảo mật: JWT trong localStorage (XSS risk), thiếu rate limiting, CORS quá mở, console.log sensitive data, thiếu input sanitization. |
| **Dùng khi** | Security audit toàn diện, fix vulnerabilities, implement security best practices. |
| **Cách dùng** | _"Dùng skill security-auditor để thực hiện security audit cho authentication flow: login → token storage → refresh → protected routes"_. |
| **Kết quả** | Security report với severity levels, actionable fixes cho mỗi vulnerability, hardened auth flow. |

**Áp dụng cụ thể cho iCare**:
- **P0**: Chuyển JWT từ localStorage → httpOnly cookie
- **P0**: Thêm rate limiting cho `/auth/token` (slowapi)
- **P1**: CORS origins từ environment variable
- **P1**: Remove `console.log` trong production
- **P2**: Add CSP headers, HSTS

---

## 7. Skills cho Testing & Quality

### 7.1 `tdd-workflow`

| | |
|---|---|
| **Tại sao** | Dự án hiện tại **không có test nào**. Đây là critical risk cho production system. Cần bắt đầu với unit tests cho business logic trong services. |
| **Dùng khi** | Viết tests cho features mới hoặc refactored code. |
| **Cách dùng** | _"Dùng skill tdd-workflow để viết tests cho `meeting_service.create_meeting()` trước khi refactor"_. |
| **Kết quả** | Test suite đáng tin cậy: unit tests cho services, integration tests cho API endpoints, confidence khi refactor. |

**Áp dụng cụ thể cho iCare**:
```
tests/
├── unit/
│   ├── test_meeting_service.py
│   ├── test_delegate_service.py
│   └── test_attendance_service.py
├── integration/
│   ├── test_meeting_api.py
│   └── test_auth_api.py
└── conftest.py  # Fixtures, test DB setup
```

---

### 7.2 `webapp-testing`

| | |
|---|---|
| **Tại sao** | Frontend cần E2E testing cho critical flows: login, tạo cuộc họp, quản lý đại biểu, xem dashboard real-time. |
| **Dùng khi** | Viết E2E tests cho critical user flows. |
| **Cách dùng** | _"Dùng skill webapp-testing để viết Playwright tests cho flow: Login → Tạo Meeting → Invite Delegates → View Dashboard"_. |
| **Kết quả** | E2E test suite chạy được trong CI/CD, catch regressions trước khi deploy. |

---

### 7.3 `code-reviewer` / `vibe-code-auditor`

| | |
|---|---|
| **Tại sao** | Codebase có nhiều code smells: typos (`reuest`, `exitsting`), dead code (commented routers), duplicate constants (`VN_TZ` defined 2 lần). Cần systematic cleanup. |
| **Dùng khi** | Review code quality, tìm code smells, cleanup technical debt. |
| **Cách dùng** | _"Dùng skill code-reviewer để review toàn bộ services/ directory và tạo danh sách code smells cần fix"_. |
| **Kết quả** | Clean codebase: no dead code, consistent naming, proper error handling, documented functions. |

---

## 8. Skills Cross-cutting (dùng chung)

### 8.1 `senior-architect`

| | |
|---|---|
| **Tại sao** | Khi cần quyết định kiến trúc lớn: có nên tách microservices không? Dùng message queue nào? Caching strategy? Skill này cho perspective toàn diện. |
| **Dùng khi** | Major architectural decisions, technology selection, system design. |
| **Cách dùng** | _"Dùng skill senior-architect để đánh giá: nên giữ monolith hay tách meeting service thành microservice riêng?"_ |
| **Kết quả** | Architecture Decision Record với trade-off analysis, recommended approach, migration path. |

---

### 8.2 `writing-plans` / `concise-planning`

| | |
|---|---|
| **Tại sao** | Mỗi phase của refactoring cần implementation plan rõ ràng trước khi code. Tránh refactor không có kế hoạch → break existing functionality. |
| **Dùng khi** | Trước khi bắt đầu một phase mới trong roadmap. |
| **Cách dùng** | _"Dùng skill writing-plans để tạo implementation plan cho Phase 2: Backend Restructuring"_. |
| **Kết quả** | Checklist chi tiết, ordered tasks, dependencies rõ ràng, estimated effort, rollback plan. |

---

### 8.3 `documentation`

| | |
|---|---|
| **Tại sao** | API documentation hiện tại chỉ có auto-generated Swagger (nhờ FastAPI). Thiếu: architecture docs, deployment guide, developer onboarding guide. |
| **Dùng khi** | Tạo hoặc cập nhật documentation. |
| **Cách dùng** | _"Dùng skill documentation để tạo Architecture Decision Records cho những thay đổi trong Phase 1-4"_. |
| **Kết quả** | Comprehensive docs: API docs có descriptions, architecture docs, deployment runbook, onboarding guide cho new developers. |

---

### 8.4 `git-pr-review`

| | |
|---|---|
| **Tại sao** | Khi refactoring lớn, mỗi thay đổi nên là 1 PR có description rõ ràng. Skill này giúp generate PR descriptions từ commit history. |
| **Dùng khi** | Tạo PR descriptions, review changes trước khi merge. |
| **Cách dùng** | _"Dùng skill git-pr-review để tạo PR description cho branch `refactor/backend-repository-pattern`"_. |
| **Kết quả** | Structured PR descriptions: what changed, why, how to test, breaking changes. |

---

## 9. Thứ tự sử dụng đề xuất

### Phase 1 — Security Hardening (Tuần 1-2)
```
1. security-auditor     → Audit toàn bộ security issues
2. fastapi-pro          → Fix auth middleware, add rate limiting
3. react-patterns       → Fix JWT storage, add Error Boundary
```

### Phase 2 — Backend Restructuring (Tuần 3-5)
```
4. backend-architect    → Design Clean Architecture layers
5. writing-plans        → Plan implementation chi tiết
6. database-design      → Optimize schema & indexes
7. pydantic-models-py   → Redesign API schemas
8. api-patterns         → Standardize response formats
9. database             → Implement repository pattern + migrations
10. tdd-workflow        → Write tests cho refactored code
```

### Phase 3 — Frontend Modernization (Tuần 6-8)
```
11. react-patterns      → Component decomposition
12. zustand-store-ts    → Unified state management
13. frontend-design     → Design system & UX improvements
14. design-spells       → Micro-animations cho dashboard
15. react-component-performance → Optimize real-time updates
```

### Phase 4 — Quality & DevOps (Tuần 9-10)
```
16. webapp-testing      → E2E tests cho critical flows
17. code-reviewer       → Cleanup code smells
18. docker-expert       → Production Docker setup
19. documentation       → API docs, architecture docs
20. git-pr-review       → PR workflow cho team
```

---

## Quick Reference Card

| Tôi muốn... | Dùng skill |
|---|---|
| Refactor một API endpoint | `fastapi-pro` |
| Tạo Pydantic schema mới | `pydantic-models-py` |
| Tối ưu database query | `database` + `database-design` |
| Chuẩn hóa API response format | `api-patterns` |
| Thiết kế kiến trúc backend | `backend-architect` |
| Tách component React quá lớn | `react-patterns` |
| Tạo Zustand store mới | `zustand-store-ts` |
| Cải thiện UI/UX | `frontend-design` + `design-spells` |
| Fix performance issue FE | `react-component-performance` |
| Audit security vulnerabilities | `security-auditor` |
| Viết unit test | `tdd-workflow` |
| Viết E2E test | `webapp-testing` |
| Review code quality | `code-reviewer` |
| Tối ưu Docker setup | `docker-expert` |
| Debug lỗi phức tạp | `systematic-debugging` |
| Lập kế hoạch implementation | `writing-plans` |
| Viết documentation | `documentation` |
| Review kiến trúc tổng thể | `architect-review` |
| Quyết định công nghệ | `senior-architect` |
| Tạo PR description | `git-pr-review` |

---

> **Lưu ý**: Mỗi khi dùng skill, hãy yêu cầu agent **đọc file SKILL.md trước** bằng cách nói:
> _"Đọc skill [tên-skill], sau đó thực hiện [task cụ thể]"_
>
> Skills nằm tại: `C:\Users\Admin\.gemini\antigravity\skills\[tên-skill]\SKILL.md`
