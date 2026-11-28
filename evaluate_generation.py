"""Generate the six reported failures from saved evidence, pacing API requests."""
import argparse
import json
from pathlib import Path
import time

from groq import RateLimitError
from llm import generate_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', nargs='+', type=int, default=[1, 3, 5, 6, 9, 10])
    args = parser.parse_args()
    report = json.loads(Path('evaluation_results.json').read_text(encoding='utf-8'))
    output = Path('generation_results.json')
    answers = json.loads(output.read_text(encoding='utf-8')) if output.exists() else []
    for result in report:
        if result['number'] not in args.questions:
            continue
        for attempt in range(4):
            try:
                answer = generate_answer(result['question'], result['sources'])
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                print('Rate limit; retrying in 30 seconds.', flush=True)
                time.sleep(30)
        answers = [a for a in answers if a['number'] != result['number']]
        answers.append({'number': result['number'], 'answer': answer})
        Path('generation_results.json').write_text(json.dumps(answers, indent=2), encoding='utf-8')
        print(json.dumps(answers[-1]), flush=True)
        if result['number'] != max(args.questions):
            time.sleep(30)


if __name__ == '__main__':
    main()
