import requests
import re

def speech_fluency_analyzer(text, language='en-US', max_penalty=50):
    """
    Analyzes transcribed speech for fluency issues using LanguageTool API (lenient on grammar)
    and custom detection for stutters, fillers, and stop words.
    
    Args:
    - text (str): Input text from speech-to-text.
    - language (str): Language code (e.g., 'en-US').
    - max_penalty (int): Cap on total score deduction for leniency.
    
    Returns:
    - dict: Summary with fluency score, filler details, stutter details, and API matches (filtered).
    """
    if not text.strip():
        return {'fluency_score': 0, 'fillers': {}, 'stutters': {}, 'api_matches': []}
    
    # Step 1: LanguageTool API Call with Lenient Settings
    url = 'https://api.languagetoolplus.com/v2/check'
    data = {
        'text': text,
        'language': language,
        'enabledOnly': 'false',
        'level': 'default',  # Lenient mode, not picky
        'disabledRules': 'WHITESPACE_RULE,COMMA_WHITESPACE,COMMA_PARENTHESIS_WHITESPACE,PUNCTUATION_PARAGRAPH_END,GERUNDI_FORM,EN_UNITY_CONJUNCTION'  # Disable strict grammar rules[2]
    }
    
    try:
        response = requests.post(url, data=data)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        return {'fluency_score': None, 'fillers': {}, 'stutters': {}, 'api_matches': []}
    
    result = response.json()
    api_matches = result.get('matches', [])
    
    # Filter API matches to speech-relevant (e.g., repetitions, redundancy)
    speech_relevant_matches = [m for m in api_matches if m['rule']['category']['id'] in ['REDUNDANCY', 'STYLE', 'REPETITIONS']]
    
    # Step 2: Custom Detection for Fillers and Stutters
    words = re.findall(r'\b\w+\b', text.lower())  # Extract words ignoring punctuation
    
    # Common filler/stop words (expandable for your project)
    filler_words = ['um', 'uh', 'ah', 'er', 'like', 'you know', 'so', 'actually', 'basically', 'right', 'well', 'i mean', 'sort of', 'kind of']
    
    # Count fillers (including phrases)
    filler_counts = {fw: text.lower().count(fw) for fw in filler_words}
    total_fillers = sum(filler_counts.values())
    
    # Detect repeated words (potential stutters, ignoring common short words)
    repeated_words = []
    prev = None
    for w in words:
        if w == prev and w not in ['i', 'a', 'the', 'and', 'or', 'but']:
            repeated_words.append(w)
        prev = w
    
    repeated_word_counts = {}
    for w in set(repeated_words):
        repeated_word_counts[w] = repeated_words.count(w)
    total_repeats = len(repeated_words)
    
    # Step 3: Compute Fluency Score (Lenient, Speech-Focused)
    word_count = len(words)
    filler_penalty = min(total_fillers * 5, max_penalty / 2)  # -5 per filler, capped
    repeat_penalty = min(total_repeats * 10, max_penalty / 2)  # -10 per repeat, capped
    total_penalty = filler_penalty + repeat_penalty
    fluency_score = max(0, 100 - total_penalty)
    
    # Summary
    summary = {
        'fluency_score': fluency_score,
        'total_fillers': total_fillers,
        'filler_breakdown': {k: v for k, v in filler_counts.items() if v > 0},
        'total_stutters': total_repeats,
        'stutter_breakdown': repeated_word_counts,
        'api_speech_issues': [
            {
                'message': match['message'],
                'context': match['context']['text'],
                'suggestions': [rep['value'] for rep in match.get('replacements', [])]
            } for match in speech_relevant_matches
        ]
    }
    
    return summary

# Example Usage
speech_text = "um I I just wanted to uh say that that this is like really good actually you know"
analysis = speech_fluency_analyzer(speech_text)

print(f"Fluency Score: {analysis['fluency_score']:.2f}/100 (Focused on speech flow, lenient on grammar)")
print(f"Total Fillers/Stop Words: {analysis['total_fillers']}")
print("Filler Breakdown:", analysis['filler_breakdown'])
print(f"Total Stutters/Repeats: {analysis['total_stutters']}")
print("Stutter Breakdown:", analysis['stutter_breakdown'])
print("Relevant API Issues (Speech-Focused):")
for issue in analysis['api_speech_issues']:
    print(f"- {issue['message']}: Context: '{issue['context']}' Suggestions: {issue['suggestions']}")
