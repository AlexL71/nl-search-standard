# 자연어 검색 표준 모델의 요구사항

논문 <표 3>의 요구사항 13개와, 이 저장소에서 각 요구사항을 확인할 수 있는 위치이다. 필수는 10개, 권장은 3개이다.

| 단계 | 번호 | 요구사항 | 구분 | 확인할 파일 |
|---|---|---|---|---|
| 메타데이터 | M1 | 필수 항목으로 모든 데이터셋을 기술한다 | 필수 | `metadata/schema.json` |
| | M2 | 수치는 원문에서 추출하고 LLM 생성 글과 구분한다 | 필수 | `metadata/schema.json`의 `x-method` |
| | M3 | 원문마다 다른 내용은 불확실성 항목에 기록한다 | 필수 | `metadata/examples/74.json`의 `uncertainty` |
| | M4 | 여러 주제와 태스크, 클래스 예시를 추가한다 | 권장 | `config/subjects.yaml`, `config/tasks.yaml` |
| 처리 | P1 | 메타데이터 문서와 원문을 함께 색인한다 | 필수 | `search_model/documents.py`, `search_model/index.py` |
| | P2 | 벡터 검색과 키워드 검색의 순위를 결합한다 | 필수 | `search_model/search.py` |
| | P3 | 질의의 단어 수에 따라 두 검색의 가중치를 조정한다 | 필수 | `search_model/search.py` |
| | P4 | 설정값은 별도의 개발용 질의로 정하고 공개한다 | 필수 | `config/search.yaml`, `evaluation/development/` |
| | P5 | 임베딩 모델을 교체할 수 있도록 분리하여 구성한다 | 권장 | `search_model/embed.py` |
| 평가 | E1 | 평가 질의를 유형별로 구성한다 | 필수 | `evaluation/queries.csv` |
| | E2 | 복수의 평가자가 질의와 정답을 규칙에 따라 판정한다 | 필수 | `evaluation/select_queries.py`, `evaluation/votes/` |
| | E3 | 같은 질의로 기존 검색과 비교하여 유의성을 확인한다 | 필수 | `evaluation/evaluate.py` |
| | E4 | 검색 방식 등 구성 요소를 바꾸어 비교한다 | 권장 | `evaluation/evaluate.py` |

메타데이터 항목이 가이드라인의 어떤 항목과 대응하는지는 `metadata/schema.json`의 `x-guideline`에 적었다.
