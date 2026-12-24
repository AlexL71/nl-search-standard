# 공공 AI 학습데이터 포털의 자연어 검색을 위한 표준 모델

논문 「공공 AI 학습데이터 포털의 자연어 검색을 위한 표준 모델: 메타데이터, 처리, 평가 절차와 AI Hub 적용 사례」의 코드와 평가 자료이다.
표준 모델의 요구사항, 검색 코드, 평가 질의 634개, 평가자의 판정, 검색 결과의 순위를 담았으며, 논문의 검색 성능과 유의성 검정을 다시 계산할 수 있다.

*Code and evaluation data for the paper "A Standard Model for Natural Language Search on Public AI Training-Data Portals: Metadata, Processing and Evaluation with a Case Study of AI Hub".*

## 결과

| 질의 유형 | 질의 수 | AI Hub 검색 | 키워드 검색 | 벡터 검색 | 제안 모델 |
|---|---|---|---|---|---|
| 일상어 | 148 | 14% | 93% | 99% | 99% |
| 문장 | 147 | 0% | 86% | 100% | 100% |
| 제목 단어 | 120 | 27% | 95% | 87% | 92% |
| 소개 글 단어 | 116 | 93% | 97% | 90% | 96% |
| 설명서 단어 | 103 | 48% | 92% | 75% | 89% |
| 평균 | | 36% | 93% | 90% | 95% |

제목 단어는 첫 번째 결과가 정답인 비율(Hit@1), 나머지는 정답이 상위 10위 안에 포함된 비율(Hit@10)이다. 단어 질의는 정답이 여러 개일 수 있으며, 그중 하나라도 있으면 맞은 것으로 본다.
단어 질의 세 유형에서는 제안 모델과 키워드 검색의 차이가 유의하지 않았다.
유의성 검정과 구성 요소를 바꾼 비교는 [evaluation/results/report.md](evaluation/results/report.md)에 있다.

## 구성

| 위치 | 내용 |
|---|---|
| [STANDARD.md](STANDARD.md) | 표준 모델의 요구사항 13개와 확인할 파일 |
| `metadata/` | 메타데이터 항목의 정의(`schema.json`), 작성 예시, 적용한 데이터셋 867종의 번호 |
| `config/` | 검색 설정값, 주제 53개, 데이터 유형과 인공지능 태스크 목록 |
| `search_model/` | 청크 분할, 색인, 벡터 검색과 키워드 검색의 결합 |
| `evaluation/` | 평가 질의, 후보 질의, 평가자 4종의 판정, 프롬프트, 검색 결과의 순위, 평가 코드 |
| `tests/` | 논문의 결과와 코드의 동작을 확인하는 테스트 |

## 논문의 결과 다시 계산하기

Python만 있으면 되고(3.13에서 확인), 추가 라이브러리와 API 키는 필요하지 않다.

```bash
python evaluation/select_queries.py    # 공개한 판정 4종으로 확정되는 질의 선정 결과
python evaluation/evaluate.py          # 표 2, 표 6, McNemar 검정, 구성 요소를 바꾼 비교
```

## 다른 포털에 적용하기

1. 필요한 라이브러리를 설치하고, `.env.example`을 `.env`로 복사하여 Gemini API 키를 넣는다. 다른 임베딩 모델을 사용하려면 `search_model/embed.py`만 바꾼다.

   ```bash
   pip install -r requirements.txt
   ```

2. 데이터셋마다 파일 두 개를 만든다. `data/records/<번호>.json`은 `metadata/schema.json`을 따르는 메타데이터이고, `data/sources/<번호>.json`은 아래 형식의 원문이다. 번호는 숫자로 쓴다. 설명서가 없으면 `manual`을 비워 둔다.

   ```json
   {"dataset_id": "1", "title": "제목", "tags": ["태그"], "field": "분야", "data_type": "이미지", "intro": "소개 글",
    "page": {"데이터 개요": "상세 페이지의 본문"}, "manual": "설명서의 본문"}
   ```

3. 색인을 만들고 검색한다.

   ```bash
   python -m search_model.index
   python -m search_model.search "어린이 한국어 목소리 녹음"
   ```

4. 개발용 질의로 `config/search.yaml`의 설정값을 정한 뒤, 평가 질의를 새로 구성하여 기존 검색과 비교한다. `evaluation/run_search.py`는 검색 방식별 순위를 저장하고 `evaluation/evaluate.py --rankings`는 그 결과를 정리한다.

## 포함하지 않은 자료

AI Hub의 상세 페이지와 설명서, 이를 바탕으로 만든 메타데이터 867건과 색인은 넣지 않았다. AI Hub 이용약관은 서비스에서 얻은 정보를 복제하거나 제공할 때 사전 승인을 받도록 정하고 있기 때문이다. `metadata/examples/`에는 항목을 설명하기 위한 예시 한 건만 두었다.

`evaluation/results/aihub_search.jsonl`은 AI Hub의 데이터 찾기 기능(전체 옵션, 기본 정렬인 최신순, 처음 80개)에 같은 질의를 입력하여 얻은 데이터셋 번호이다. 2026년 11월 25일부터 12월 24일 사이에 수집하였으며, 질의마다 수집한 날짜를 적었다.

## 평가자

Gemini 3.1 Pro, Nemotron 3 Ultra, K-EXAONE, Qwen 3.8 27B, gpt-oss-120b의 판정을 사용하였다. 처음에는 Gemma 4 31B도 포함하였으나 전체 항목의 8%만 답하여 제외하였다. 수정안을 고르는 두 번째 검토에는 Gemini를 제외한 네 모델이 참여하였다. 단어 질의는 Nemotron 3 Ultra가 응답하지 않아 나머지 네 모델이 검토하였으며, 2대 2는 과반이 아니므로 제외하였다.

K-EXAONE의 판정 파일은 이용약관의 결과물 표시 조항(제7조 제7항)이 확인되지 않아 공개하지 않았다. 공개한 판정만으로 후보 741개 가운데 632개의 선정 여부가 확정되며, 모두 `evaluation/queries.csv`와 같다. 나머지 109개의 선정과 논문에 제시한 평가자 간 일치도를 다시 계산하려면 K-EXAONE의 판정도 필요하다.

## 출처

데이터셋 정보의 출처는 [AI Hub](https://www.aihub.or.kr)이며, AI Hub의 데이터는 한국지능정보사회진흥원의 사업결과이다. 이 저장소는 AI Hub와 한국지능정보사회진흥원의 공식 자료가 아니다.

## 라이선스

비영리 목적으로만 사용할 수 있다.

- 코드와 설정 파일: [PolyForm Noncommercial License 1.0.0](LICENSE)
- 문서와 평가 자료(`README.md`, `STANDARD.md`, `metadata/`, `evaluation/`의 자료 파일): [CC BY-NC 4.0](LICENSE-DATA)

AI Hub에서 온 정보(데이터셋의 번호와 제목, 원문에서 추출한 단어, 검색 결과 등)와 각 언어 모델의 이름에는 원래 권리자의 조건이 적용된다.
