"""Predeclared combinations and a common six-second camera contract."""

from itertools import product

VEHICLES = {
    "coupe": ("双门轿跑", "a low two-door sports coupe, long front and sloping roof"),
    "suv": ("SUV", "a tall five-door SUV with an upright roof and enclosed rear cargo area"),
    "pickup": ("皮卡", "a four-door pickup truck with a distinct visible open cargo bed"),
    "wagon": ("旅行车", "a low five-door station wagon with an elongated horizontal roof and a rear liftgate"),
    "sedan": ("四门轿车", "a four-door sedan, separate trunk, clearly defined three-box body"),
}
PAINTS = {
    "blue": ("深蓝", "saturated metallic navy blue, clearly blue rather than silver"),
    "red": ("赛车红", "saturated scarlet red"),
    "silver": ("银灰", "bright neutral silver metallic with crisp specular highlights"),
    "green": ("墨绿", "noticeably green deep emerald metallic, avoid black or blue"),
    "black": ("曜石黑", "deep neutral gloss black"),
}
ENVIRONMENTS = {
    "rail": ("日落海滨护栏", "Keep the original coastal concrete overlook, ocean and the metal guardrail from the reference, in warm dusk light."),
    "stone": ("暮色海崖石墙", "Along the same coastal drive use a clearly visible low pale stone retaining wall in place of the metal rail. Keep open sea and distant horizon above it, with cool blue dusk light on the damp paved turnout."),
}
CAMERA = (
    "Use <Video 1> as the six-second camera and timing reference. Recreate one continuous medium shot, "
    "with one parked vehicle and still wheels. Keep the vehicle center, apparent size and shoulder height "
    "in the frame close to the reference throughout. Start from the same left rear three-quarter angle. "
    "Move towards the left side at the reference's pace. End at the left side profile. "
    "Use the same direction and approximate time of motion. Keep a cinematic photographic look, real daylight "
    "with believable window transmission, sharp paint reflections and contact under both visible tires. "
    "Retain the framing throughout the shot. Do not cut away or add people, text, or logos."
)


def plan():
    return [
        {
            "id": f"variant-{index:03d}", "index": index, "vehicle_id": vehicle_id, "vehicle": vehicle[0],
            "paint_id": paint_id, "paint": paint[0], "environment_id": place_id, "environment": place[0],
            "title": f"{vehicle[0]} / {paint[0]} / {place[0]}", "worker": 2 + (index - 1) % 3,
            "prompt": (
                f"{CAMERA} Replace the featured car with {vehicle[1]}. The body paint is {paint[1]}. {place[1]} "
                "Hold the specified body, paint and setting through the opening, middle and ending frames."
            ),
        }
        for index, ((vehicle_id, vehicle), (paint_id, paint), (place_id, place)) in enumerate(
            product(VEHICLES.items(), PAINTS.items(), ENVIRONMENTS.items()), 1
        )
    ]
