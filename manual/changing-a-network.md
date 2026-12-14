# Changing a network

A network's tables are never changed in place: every change returns a new network, and the old one stays as it
was, so that a network and its changed copy can be run side by side and compared. A changed network keeps the
parameters (`bike_speed`, `walk_speed`) and the credit of the one it was made from.

| Change | Method | What it returns |
|---|---|---|
| Close links | `network.close(link_ids)` | A network without those links. |
| Change values of links | `network.update(link_ids, **columns)` | A network whose links take the values given, for example `capacity_veh_h=1800`: one value for all, or a list with one value per link. A new column is added, missing on the other links. |
| Add or replace a link column | `network.with_column(name, values)` | A network whose links have the column: a list with one value per link, or a pandas Series by `link_id` (the links it does not name get a missing value). |
| Add links | `network.add_links(table)` | A network with the rows of a links table appended. |
| Replace a table | `network.replace(nodes=None, links=None, zones=None)` | A network with the tables given replaced, the others kept. |
| Give zones a centroid | `network.connect()` | See [Zones, centroids and connectors](zones). |

The demand changes the same way: `demand.scale(factor)` multiplies every row's trips, and `demand.replace(table)`
gives a demand on the same network from another table. Transit lines made for a network run on any changed copy
of it that still has the nodes their stops are joined to.

## Closing a link: two runs compared

This example runs DOTNET as it is, closes its busiest car link, runs it again, and compares the trips per hour of
each mode and the car flows of the links:

```python
import pandas as pd
import openmobinet as omn

dotnet = omn.case("dotnet")
before = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)

cars = before.links[before.links["mode"] == "car"]
busiest = cars.sort_values("flow", ascending=False)["link_id"].iloc[0]
closed = dotnet.network.close([busiest])
after = omn.run(closed, dotnet.demand, dotnet.classes, dotnet.transit)

def trips_by_mode(result):
    return result.modes.groupby("mode")["trips_per_h"].sum()

compare = pd.DataFrame({"before": trips_by_mode(before), "after": trips_by_mode(after)})
compare["change"] = compare["after"] - compare["before"]
print(compare.round(1))

key = ["link_id", "mode"]
flows = before.links[key + ["flow"]].merge(after.links[key + ["flow"]], on=key, how="left",
                                           suffixes=("_before", "_after"))
flows["change"] = flows["flow_after"].fillna(0.0) - flows["flow_before"]
print(flows[flows["mode"] == "car"].sort_values("change").iloc[[0, 1, 2, -3, -2, -1]].round(1).to_string(index=False))
```

```
          before    after  change
mode
bike     12482.3  12584.6   102.3
car      17626.6  17479.2  -147.3
transit   9675.2   9719.9    44.7
walk       135.0    135.3     0.3
  link_id mode  flow_before  flow_after  change
  car:7-8  car       2481.4         NaN -2481.4
  car:8-9  car       2053.6       187.4 -1866.3
 car:9-10  car       1729.9       845.6  -884.3
car:35-29  car       2309.2      3059.5   750.3
car:31-32  car       2375.2      3197.8   822.6
  car:2-3  car         17.2      1192.0  1174.8
```

The busiest car link, `car:7-8`, carried 2 481 vehicles per hour. Without it (its flow after is missing: the
link is no longer in the network), 147 car trips per hour leave the car: 102 for the bike, 45 for transit. The
two links that follow it, `car:8-9` and `car:9-10`, lose 1 866 and 884 vehicles per hour, and other streets take
the traffic; the largest gain, 1 175 vehicles per hour, is on `car:2-3`. The car's mean trip time rises from 9.73 to 10.27 minutes and its
vehicle hours from 2 857 to 2 991 per hour (both from `summary()`). On the laptop of
[Getting started](getting-started), the two runs took 1.06 and 1.30 seconds.

## Other changes

Each of these lines makes a new network from DOTNET's; any of them can be run and compared as above.

```python
import pandas as pd
import openmobinet as omn

network = omn.case("dotnet").network

# Twice the capacity on both directions of one street (vehicles per hour, one value per link).
wider = network.update(["car:7-8", "car:8-7"], capacity_veh_h=[7032.0, 6982.0])

# A toll of 2 euros on the same street: the column toll_eur, priced by each class's coefficient car.toll_eur.
tolled = network.with_column("toll_eur", pd.Series({"car:7-8": 2.0, "car:8-7": 2.0}))

# A new road between two nodes, both directions; its length is the straight line between them.
new_road = pd.DataFrame({
    "link_id": ["car:13-8", "car:8-13"],
    "upstream": ["n13", "n8"],
    "downstream": ["n8", "n13"],
    "modes": ["car", "car"],
    "car_speed_km_h": [50.0, 50.0],
    "capacity_veh_h": [1800.0, 1800.0],
    "road_class": ["secondary", "secondary"],
})
extended = network.add_links(new_road)
print(extended.links.tail(2)[["link_id", "length_m"]])
```

```
      link_id     length_m
408  car:13-8  1411.999467
409  car:8-13  1411.999467
```

A toll is priced only by a class's coefficient `car.toll_eur`, which DOTNET's classes do not give: a run on the
tolled network without it prices no toll and warns of each class (`tolls_not_priced`). Given at 0.6 per euro, as
DOTNET prices a euro of a fare, 2 euros cost 1.2, as much as 12 minutes of driving at 0.1 per minute (see
[Classes and costs](classes-and-costs)):

```python
classes = omn.case("dotnet").classes.to_dict()
for one in classes.values():
    one["coefficients"]["car.toll_eur"] = 0.6
paying = omn.Classes(classes)
```
