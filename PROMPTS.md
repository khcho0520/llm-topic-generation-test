# Prompts

The prompts are in Korean. Braces mark the parts that are filled in. All calls use temperature 0. Source: `scripts/topicgpt_test.py`.

## 1. Generation, one headline at a time (`gen_prompt`)

*You are an analyst who sorts news headlines by topic. Use an existing topic if the headline belongs to one; otherwise propose one new topic. Output: [number] name, or [new] name: one-sentence description. Name: a noun phrase of up to 10 characters; description: up to 40 characters.*

```text
당신은 뉴스 헤드라인을 주제별로 분류하는 분석가입니다. 지금까지 만든 주제 목록을 보고, 새 헤드라인이 기존 주제 중 하나에 속하면 그 주제를 그대로 쓰고, 어디에도 속하지 않으면 새 주제를 하나 제안합니다.

지금까지의 주제 목록:
[1] {name 1}: {description 1}
[2] {name 2}: {description 2}

헤드라인: {headline}

출력 형식 (한 줄만):
  기존 주제이면  → [번호] 주제명
  새 주제이면    → [새] 주제명: 한 문장 설명
주제명은 10자 이내의 명사구, 설명은 40자 이내로 쓰세요. 다른 말은 쓰지 마세요.
```

## 2. Generation with two seed topics

*As above, starting from two broad seed topics (transport; culture and arts), with the added instruction that topics must be general fields at the same level as the first two and not single events, persons, companies, or places.*

```text
당신은 뉴스 헤드라인을 주제별로 분류하는 분석가입니다. 지금까지 만든 주제 목록을 보고, 새 헤드라인이 기존 주제 중 하나에 속하면 그 주제를 그대로 쓰고, 어디에도 속하지 않으면 새 주제를 하나 제안합니다.

지금까지의 주제 목록:
[1] 교통·운송: 도로, 철도, 항공, 해운 등 이동과 물류에 관한 뉴스
[2] 문화·예술: 공연, 전시, 출판, 대중문화 등 문화 활동에 관한 뉴스

헤드라인: {headline}

주제는 목록의 처음 두 주제와 같은 수준의 일반적인 분야여야 합니다. 개별 사건, 인물, 기업, 지역 이름을 주제로 만들지 말고, 그 사건이 속하는 분야를 주제로 하세요. 헤드라인이 기존 분야에 속하면 새 주제를 만들지 마세요.
출력 형식 (한 줄만):
  기존 주제이면  → [번호] 주제명
  새 주제이면    → [새] 주제명: 한 문장 설명
주제명은 10자 이내의 명사구, 설명은 40자 이내로 쓰세요. 다른 말은 쓰지 마세요.
```

## 3. Batch generation, 1,000 headlines in one prompt (`run_generation_batch`)

*Read all the headlines and write a list of topics that covers them. One line per topic: [number] name: one-sentence description.*

```text
당신은 뉴스 헤드라인을 주제별로 분류하는 분석가입니다. 아래 헤드라인 전체를 읽고, 이 헤드라인들을 포괄하는 주제 목록을 만드세요.

헤드라인:
1. {headline 1}
2. {headline 2}
...

출력 형식 (주제마다 한 줄):
  [번호] 주제명: 한 문장 설명
주제명은 10자 이내의 명사구, 설명은 40자 이내로 쓰세요. 주제 목록 외의 다른 말은 쓰지 마세요.
```

## 4. Assignment (`assign_prompt`)

*Assign the headline to the topic that fits best. If no topic fits, output 0. Output one topic number only.*

```text
다음 뉴스 헤드라인을 아래 주제 목록 가운데 가장 잘 맞는 하나에 배정하세요. 맞는 주제가 없으면 0을 출력하세요.

주제 목록:
[1] {name 1}: {description 1}
[2] {name 2}: {description 2}

헤드라인: {headline}

출력: 주제 번호 하나만 (숫자만). 다른 말은 쓰지 마세요.
```

## 5. Second pass for declined documents (`assign_prompt_forced`)

*Assign the headline to the closest topic. Choose one even if the fit is not complete.*

```text
다음 뉴스 헤드라인을 아래 주제 목록 가운데 가장 가까운 하나에 배정하세요. 완전히 맞지 않더라도 반드시 하나를 고르세요.

주제 목록:
[1] {name 1}: {description 1}
[2] {name 2}: {description 2}

헤드라인: {headline}

출력: 주제 번호 하나만 (숫자만). 다른 말은 쓰지 마세요.
```

The one-sentence descriptions of the K-means clusters use `distill_theme` in `core/models/qualit/labeling.py`.
