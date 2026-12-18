# Example recommendations

Three users (few, typical and many ratings). Model: MF + popularity (α=1). Movies already rated are never recommended.

### User 451 (31 past ratings)

**Favourite past movies**

| title                                      | genres                                      |   rating |
|:-------------------------------------------|:--------------------------------------------|---------:|
| Silence of the Lambs, The (1991)           | Crime|Horror|Thriller                       |        5 |
| Time to Kill, A (1996)                     | Drama|Thriller                              |        5 |
| Truth About Cats & Dogs, The (1996)        | Comedy|Romance                              |        5 |
| Rumble in the Bronx (Hont faan kui) (1995) | Action|Adventure|Comedy|Crime               |        5 |
| Fargo (1996)                               | Comedy|Crime|Drama|Thriller                 |        5 |
| Leaving Las Vegas (1995)                   | Drama|Romance                               |        5 |
| Sense and Sensibility (1995)               | Drama|Romance                               |        5 |
| Toy Story (1995)                           | Adventure|Animation|Children|Comedy|Fantasy |        5 |

**Top 10 recommendations (MF + popularity (α=1))**

|   rank | title                                        | genres                      |   predicted rating |
|-------:|:---------------------------------------------|:----------------------------|-------------------:|
|      1 | Pulp Fiction (1994)                          | Comedy|Crime|Drama|Thriller |               4.8  |
|      2 | Shawshank Redemption, The (1994)             | Crime|Drama                 |               4.71 |
|      3 | Forrest Gump (1994)                          | Comedy|Drama|Romance|War    |               4.34 |
|      4 | American Beauty (1999)                       | Drama|Romance               |               4.78 |
|      5 | Fight Club (1999)                            | Action|Crime|Drama|Thriller |               4.72 |
|      6 | Schindler's List (1993)                      | Drama|War                   |               4.64 |
|      7 | Usual Suspects, The (1995)                   | Crime|Mystery|Thriller      |               4.54 |
|      8 | Memento (2000)                               | Mystery|Thriller            |               4.81 |
|      9 | Star Wars: Episode IV - A New Hope (1977)    | Action|Adventure|Sci-Fi     |               4.36 |
|     10 | Eternal Sunshine of the Spotless Mind (2004) | Drama|Romance|Sci-Fi        |               4.98 |

### User 86 (63 past ratings)

**Favourite past movies**

| title                                        | genres                            |   rating |
|:---------------------------------------------|:----------------------------------|---------:|
| Mr. & Mrs. Smith (2005)                      | Action|Adventure|Comedy|Romance   |      5   |
| Imaginarium of Doctor Parnassus, The (2009)  | Drama|Fantasy                     |      4.5 |
| Cloudy with a Chance of Meatballs (2009)     | Animation|Children|Fantasy|IMAX   |      4.5 |
| Partly Cloudy (2009)                         | Animation|Children|Comedy|Fantasy |      4.5 |
| Ocean's Eleven (2001)                        | Crime|Thriller                    |      4.5 |
| Bourne Identity, The (2002)                  | Action|Mystery|Thriller           |      4.5 |
| Eternal Sunshine of the Spotless Mind (2004) | Drama|Romance|Sci-Fi              |      4.5 |
| Matrix, The (1999)                           | Action|Sci-Fi|Thriller            |      4.5 |

**Top 10 recommendations (MF + popularity (α=1))**

|   rank | title                                                                          | genres                                          |   predicted rating |
|-------:|:-------------------------------------------------------------------------------|:------------------------------------------------|-------------------:|
|      1 | Pulp Fiction (1994)                                                            | Comedy|Crime|Drama|Thriller                     |               4.22 |
|      2 | Silence of the Lambs, The (1991)                                               | Crime|Horror|Thriller                           |               4.23 |
|      3 | Usual Suspects, The (1995)                                                     | Crime|Mystery|Thriller                          |               4.15 |
|      4 | Braveheart (1995)                                                              | Action|Drama|War                                |               3.94 |
|      5 | Raiders of the Lost Ark (Indiana Jones and the Raiders of the Lost Ark) (1981) | Action|Adventure                                |               4.15 |
|      6 | Terminator 2: Judgment Day (1991)                                              | Action|Sci-Fi                                   |               3.94 |
|      7 | Schindler's List (1993)                                                        | Drama|War                                       |               3.95 |
|      8 | Fargo (1996)                                                                   | Comedy|Crime|Drama|Thriller                     |               4.07 |
|      9 | Star Wars: Episode VI - Return of the Jedi (1983)                              | Action|Adventure|Sci-Fi                         |               4.02 |
|     10 | Lion King, The (1994)                                                          | Adventure|Animation|Children|Drama|Musical|IMAX |               4.12 |

### User 517 (360 past ratings)

**Favourite past movies**

| title                                                                  | genres                                    |   rating |
|:-----------------------------------------------------------------------|:------------------------------------------|---------:|
| Holiday Inn (1942)                                                     | Comedy|Musical                            |        5 |
| Four Weddings and a Funeral (1994)                                     | Comedy|Romance                            |        5 |
| Up (2009)                                                              | Adventure|Animation|Children|Drama        |        5 |
| Polar Express, The (2004)                                              | Adventure|Animation|Children|Fantasy|IMAX |        5 |
| Sound of Music, The (1965)                                             | Musical|Romance                           |        5 |
| Fantasia (1940)                                                        | Animation|Children|Fantasy|Musical        |        5 |
| Jungle Book, The (1967)                                                | Animation|Children|Comedy|Musical         |        5 |
| Chronicles of Narnia: The Lion, the Witch and the Wardrobe, The (2005) | Adventure|Children|Fantasy                |        5 |

**Top 10 recommendations (MF + popularity (α=1))**

|   rank | title                                                                          | genres                      |   predicted rating |
|-------:|:-------------------------------------------------------------------------------|:----------------------------|-------------------:|
|      1 | Silence of the Lambs, The (1991)                                               | Crime|Horror|Thriller       |               2.89 |
|      2 | Lord of the Rings: The Two Towers, The (2002)                                  | Adventure|Fantasy           |               3.25 |
|      3 | Pulp Fiction (1994)                                                            | Comedy|Crime|Drama|Thriller |               2.75 |
|      4 | Dances with Wolves (1990)                                                      | Adventure|Drama|Western     |               3.31 |
|      5 | Fight Club (1999)                                                              | Action|Crime|Drama|Thriller |               2.91 |
|      6 | Star Wars: Episode V - The Empire Strikes Back (1980)                          | Action|Adventure|Sci-Fi     |               2.93 |
|      7 | Back to the Future (1985)                                                      | Adventure|Comedy|Sci-Fi     |               3.1  |
|      8 | Usual Suspects, The (1995)                                                     | Crime|Mystery|Thriller      |               2.9  |
|      9 | Goodfellas (1990)                                                              | Crime|Drama                 |               3.37 |
|     10 | Raiders of the Lost Ark (Indiana Jones and the Raiders of the Lost Ark) (1981) | Action|Adventure            |               2.89 |

