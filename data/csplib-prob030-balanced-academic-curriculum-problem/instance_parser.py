"""Parser of the Essence instance files (.param) of this problem."""
import re


def parse_essence_content(content):
    """Parses raw Essence string content into a dictionary."""

    # Helper to extract values associated with 'letting <name> be <value>'
    def get_letting(name):
        pattern = fr"letting\s+{name}\s+be\s+([\s\S]*?)(?=\n\s*letting|\Z)"
        match = re.search(pattern, content)
        return match.group(1).strip() if match else None

    # Parse Scalars
    n_courses = int(get_letting("n_courses"))
    n_periods = int(get_letting("n_periods"))
    load_lb = int(get_letting("load_per_period_lb"))
    load_ub = int(get_letting("load_per_period_ub"))
    courses_lb = int(get_letting("courses_per_period_lb"))
    courses_ub = int(get_letting("courses_per_period_ub"))

    # Parse course_load (function Course --> int)
    course_load_raw = get_letting("course_load")
    course_load_map = {}
    if course_load_raw:
        pairs = re.findall(r'(\d+)\s*-->\s*(\d+)', course_load_raw)
        course_load_map = {int(k): int(v) for k, v in pairs}
    
    course_load = [course_load_map.get(i, 0) for i in range(1, n_courses + 1)]

    # Parse prerequisite (relation of Course * Course)
    prereq_raw = get_letting("prerequisite")
    prereq_tuples = []
    if prereq_raw:
        tuples = re.findall(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)', prereq_raw)
        prereq_tuples = [[int(c1), int(c2)] for c1, c2 in tuples]

    return {
        "n_courses": n_courses,
        "n_periods": n_periods,
        "load_per_period_lb": load_lb,
        "load_per_period_ub": load_ub,
        "courses_per_period_lb": courses_lb,
        "courses_per_period_ub": courses_ub,
        "course_load": course_load,
        "prerequisite": prereq_tuples
    }
